"""Independent native-pixel WFI imaging photometry. No input catalogs.

Fluxes refer to a finite empirical template (4.5 pixel radius), NOT infinite
aperture fluxes. Errors are conditional statistical estimates, excluding PSF,
centroid, background and calibration systematics. Detection scores are not
false-alarm probabilities. Coordinates are tied to the first exposure.
"""
from pathlib import Path
from types import SimpleNamespace

import asdf
import numpy as np
import pandas as pd
import roman_datamodels  # noqa: F401 - register ASDF extensions
from roman_datamodels.dqflags import pixel
from astropy.coordinates import SkyCoord
from scipy import ndimage as nd, sparse as sp
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import norm
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

Y, X = np.mgrid[-5:6, -5:6]
R = np.hypot(X, Y)
STEP = .055


def _psf(im, err, good, center, *, exclude=90., min_sn=12., max_stars=900, audit=None, bright_check=False, tables_only=False):
    smooth = nd.gaussian_filter(np.where(good, im, np.median(im[good])), .7)
    y, x = np.where((smooth == nd.maximum_filter(smooth, 5)) &
                    (im > np.median(im[good])+5*err) & nd.minimum_filter(good, 3))
    use = ((x >= 5) & (y >= 5) & (x < im.shape[1]-5) & (y < im.shape[0]-5)
           & (np.hypot(x-center[0], y-center[1]) > exclude))
    i = np.flatnonzero(use)
    i = i[np.argsort(-smooth[y[i], x[i]])[:14000]]
    x, y = x[i], y[i]
    if len(x) < 16:
        raise ValueError('Too few field peaks for empirical PSF')
    ix = (y[:, None, None]+Y, x[:, None, None]+X)
    z = np.where(good[ix], im[ix], np.nan)
    z -= np.nanmedian(z[:, R >= 4], axis=1)[:, None, None]
    peak = z[:, 5, 5]
    sn = peak / np.maximum(err[y, x], 1.4826*np.nanmedian(abs(z[:, R >= 4]), axis=1))
    wt = np.maximum(np.nan_to_num(z), 0)*(R <= 2.3)
    wt /= np.maximum(wt.sum((1, 2)), 1e-20)[:, None, None]
    dx, dy = [(wt*q).sum((1, 2)) for q in (X, Y)]
    width2 = (wt*R**2).sum((1, 2))-dx**2-dy**2
    ok = (sn > 8) & (width2 > .16) & (width2 < 2.4) & (np.hypot(dx, dy) < 1.1)
    ties = np.flatnonzero(ok)
    ties = ties[np.argsort(-sn[ties])[:3500]]
    norm = z[:, R <= 3].sum(1)
    j = np.flatnonzero(ok & (sn > min_sn) & (z[:, R > 3.2].max(1) < .32*peak)
                       & (z.min((1, 2)) > -.35*peak) & (norm > .5*peak))
    j = j[np.argsort(-sn[j])[:max_stars]]
    if len(j) < 16:
        raise ValueError(f'Insufficient clean PSF stars: {len(j)} < 16')
    def build(j):
        coords = [(a-b[j, None, None]).ravel() for a, b in ((Y, dy), (X, dx))]
        edges = np.arange(-20.5, 21)/4

        def hist(w):
            return nd.gaussian_filter(np.histogram2d(*coords, bins=[edges]*2, weights=w)[0], .83)

        ps = np.maximum(0, hist((z[j]/norm[j, None, None]).ravel())/np.maximum(hist(None), .01))
        ps[np.hypot(*np.mgrid[-20:21, -20:21]) > 18] = 0
        if not np.isfinite(ps.sum()) or ps[20, 20] < .5*ps.max() or ps.sum() <= 0:
            raise ValueError('Invalid empirical PSF core')
        return ps*16/ps.sum()

    ps = build(j)
    if audit is not None:
        audit.update(x=x[j]+dx[j], y=y[j]+dy[j], dx=dx[j], dy=dy[j], peak=peak[j],
                     snr=sn[j], norm=norm[j], width=np.sqrt(width2[j]))
        if bright_check:
            # Internal experiment only. Separate training and validation by
            # brightness-stratified rank; never change the production PSF.
            k=np.arange(len(j)); held=k%5==0; bright=k<len(j)//3
            audit.update(held=held, bright=bright)
            if ((~held)&bright).sum()>=16 and (held&bright).sum()>=4:
                templates=np.stack([build(j[~held]),build(j[~held&bright])]); audit['templates']=templates
                for tag,template in zip(('general','bright_only'),templates):
                    ii=j[held]; n=len(ii)
                    coords=np.stack([20+4*(a-b[ii,None,None]) for a,b in ((Y,dy),(X,dx))])
                    profile=nd.map_coordinates(template,coords,order=1,mode='constant')
                    obs=z[ii]; amp=np.sum(obs*profile,axis=(1,2))/np.sum(profile**2,axis=(1,2))
                    frac=np.full(len(j),np.nan)
                    frac[held]=np.linalg.norm(obs-amp[:,None,None]*profile,axis=(1,2))/np.linalg.norm(obs,axis=(1,2))
                    audit[tag]=frac
    return ps, np.c_[x+dx, y+dy][ties], len(j)


def _align(ref, sky):
    tree = cKDTree(ref)
    pairs = tree.sparse_distance_matrix(cKDTree(sky), 1.5, output_type='coo_matrix')
    delta = ref[pairs.row]-sky[pairs.col]
    hist = np.histogram2d(*delta.T, bins=151, range=[[-1.51, 1.51]]*2)[0]
    shift = (np.array(np.unravel_index(nd.gaussian_filter(hist, 1.4).argmax(), hist.shape))-75)*.02
    for tol in (.16, .09, .065, .055):
        d, k = tree.query(sky+shift)
        ok = d < tol
        if len(np.unique(k[ok])) < 9:
            raise ValueError('Registration failed: fewer than nine distinct matches')
        shift = np.median(ref[k[ok]]-sky[ok], axis=0)
    if np.median(d[ok]) > .035:
        raise ValueError('Registration scatter exceeds 35 mas')
    return shift, int(ok.sum()), np.median(d[ok])


def _basis(p):
    x, y = p.T/30
    return np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3))


def _uv(f, p):
    return _basis(p-f.shift) @ f.coef


def _area(f, p):
    # Inverse Jacobian in the local spherical offset frame; sr per pixel.
    a, b = [(_uv(f, p+h)-_uv(f, p-h))/.02 for h in np.eye(2)*.01]
    return np.deg2rad(1/3600)**2/abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])


def _mesh(data, valid):
    h, w = data.shape
    axes = [np.linspace(0, n, max(1, n//32)+1, dtype=int) for n in (h, w)]
    y, x = axes
    grid = np.full((len(y)-1, len(x)-1), np.nan)
    for i, j in np.ndindex(grid.shape):
        sl = np.s_[y[i]:y[i+1], x[j]:x[j+1]]
        v = data[sl][valid[sl]]
        if len(v) >= 24:
            grid[i, j] = np.median(v)
    if not np.isfinite(grid).any():
        raise ValueError('No valid background cells')
    grid = np.where(np.isfinite(grid), grid, np.nanmedian(grid))
    nodes = [(a[1:]+a[:-1]-1)/2 for a in axes]
    return RegularGridInterpolator(nodes, grid, bounds_error=False, fill_value=None)(
        tuple(np.meshgrid(*[np.clip(np.arange(n), a[0], a[-1]) for n, a in zip((h, w), nodes)], indexing='ij')))


def _pixels(sci, err, dq, dq2, policy):
    if policy not in ('strict', 'official', 'adaptive'):
        raise ValueError('Unknown CrowdScope DQ policy')
    numeric = np.isfinite(sci+err) & (err > 0)
    # Reference only: no claim that DNU-clear alone suffices for PSF work.
    candidate = numeric & ((dq & int(pixel.DO_NOT_USE)) == 0)
    clean = candidate & (dq == 0) & (dq2 == 0)
    warm = candidate & (dq == int(pixel.WARM)) & (dq2 == 0)
    extra = warm & (policy == 'adaptive')
    valid = clean | extra
    proposed = candidate if policy == 'official' else valid
    weight = np.where(valid, np.where(valid, err, 1.)**-2, 0.)
    weight[extra] *= .25
    counts = dict(dq_policy=policy, pixels=sci.size, numeric_pixels=int(numeric.sum()),
                  dnu_clear_numeric=int(candidate.sum()), dq2_flagged=int((dq2 != 0).sum()),
                  policy_candidates=int(proposed.sum()), safety_vetoes=int((proposed & ~valid).sum()),
                  strict_pixels=int(clean.sum()), warm_eligible=int(warm.sum()),
                  downweighted=int(extra.sum()), fit_pixels=int(valid.sum()),
                  rejected_pixels=int((~valid).sum()))
    return valid, weight, counts


def _prepare(a, path, center, radius, ref, options=None, destination=None, dq_policy='strict'):
    t = a.meta
    band = str(t.instrument.optical_element)
    if (t.exposure.type != 'WFI_IMAGE' or not band.startswith('F') or
            str(t.calibration_software_version) != '1.2.0' or t.cal_step.flux != 'INCOMPLETE' or
            any(t.cal_step[k] != 'COMPLETE' for k in ('assign_wcs', 'flat_field', 'photom', 'ramp_fit'))
            or t.get('bunit_data') not in (None, 'DN/s')):
        raise ValueError('Expected calibrated 1.2.0 WFI imaging L2 in DN/s before FluxStep')
    conv = float(t.photometry.conversion_megajanskys)
    if not np.isfinite(conv) or conv <= 0:
        raise ValueError('Invalid photometric conversion')
    wcs = t.wcs
    xy = np.asarray(wcs.invert(center.ra.deg, center.dec.deg))
    shape = np.array(a.data.shape[::-1])
    if not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy >= shape):
        raise ValueError('Target center outside detector')
    c = np.rint(xy).astype(int)
    lo = np.maximum(c-850, 0)
    sl = np.s_[lo[1]:c[1]+851, lo[0]:c[0]+851]
    im, err = [np.array(q[sl], dtype=float) for q in (a.data, a.err)]
    dq, dq2 = np.asarray(a.dq[sl]), np.asarray(a.dq2[sl])
    good = (dq == 0) & (dq2 == 0) & np.isfinite(im+err) & (err > 0)
    if good.mean() < .3:
        raise ValueError('Insufficient usable detector pixels')
    refs={} if options else None
    ps, ties, nstar = _psf(im, err, good, c-lo, audit=refs, **(options or {}))
    if refs is not None:
        from roman_training import save_refs
        save_refs(destination,path,lo,refs,ps,options)

    def offsets(p):
        sky = SkyCoord(*wcs(*p.T, with_bounding_box=False), unit='deg')
        return np.column_stack([v.arcsec for v in center.spherical_offsets_to(sky)])

    sky = offsets(ties+lo)
    if ref is None:
        shift, nm, scatter = np.zeros(2), len(sky), 0.
    else:
        shift, nm, scatter = _align(ref, sky)
    half = int(np.ceil((radius+1.4+np.linalg.norm(shift))/.095))+8
    start = np.maximum(c-half, 0)
    x, y = start-lo
    cut = np.s_[y:c[1]+half+1-lo[1], x:c[0]+half+1-lo[0]]
    sci, e, dq, dq2 = (plane[cut].copy() for plane in (im, err, dq, dq2))
    valid, weight, counts = _pixels(sci, e, dq, dq2, dq_policy)
    if valid.mean() < .45:
        raise ValueError('Less than 45 percent usable cutout')
    data = np.where(valid, sci, 0.)  # numerical workspace only
    f = SimpleNamespace(name=path.name, band=band, conv=conv, shift=shift, start=start,
                        ps=ps, data=data, w=weight, valid=valid, sky=sky+shift,
                        sci=sci, dq=dq, dq2=dq2, dq_counts=counts, clean=good[cut].copy(),
                        e=e, time=str(t.exposure.start_time))
    # Fit the inverse WCS locally and test it on independent interleaved nodes.
    for n in (13, 12):
        nodes = np.linspace(-half, half, n)
        pix = np.array(np.meshgrid(nodes, nodes)).reshape(2, -1).T+c
        p = offsets(pix)
        if n == 13:
            f.coef = np.linalg.lstsq(_basis(p), pix-start, rcond=None)[0]
        else:
            defect = np.linalg.norm(_uv(f, p+shift)+start-pix, axis=1).max()
            if not np.isfinite(defect) or defect > .025:
                raise ValueError(f'Local WCS approximation error {defect} pix')
    area = _area(f, np.zeros((1, 2)))[0]
    if not .095 < np.rad2deg(np.sqrt(area))*3600 < .125:
        raise ValueError('Unexpected WFI pixel scale')
    # The rectangular margin contains unmodeled stars. Estimate the noise
    # only in the inner disk, using the local scale for this diagnostic.
    cx, cy = _uv(f, np.zeros((1, 2)))[0]
    yy, xx = np.ogrid[:data.shape[0], :data.shape[1]]
    f.core = valid & (np.hypot(xx-cx, yy-cy)*np.rad2deg(np.sqrt(area))*3600 <= radius+.65)
    if f.core.sum() < 40:
        raise ValueError('Too few usable inner pixels')
    f.bg = _mesh(data, f.clean)
    f.model = np.zeros_like(data)
    f.audit = dict(file=f.name, band=band, psf_stars=nstar, matches=nm, median_arcsec=scatter,
                   east_arcsec=shift[0], north_arcsec=shift[1], valid_fraction=valid.mean(),
                   max_wcs_pix=defect, conversion_megajanskys=conv, center_sr=area,
                   nominal_sr=t.photometry.get('pixel_area'), template_radius_pix=4.5, **counts)
    return f


def _stamp(f, p):
    uv = _uv(f, p)
    u, v = np.rint(uv).astype(int).T
    x, y = u[:, None]+X.ravel(), v[:, None]+Y.ravel()
    ps = nd.map_coordinates(f.ps, [20+4*(y-uv[:, 1, None]), 20+4*(x-uv[:, 0, None])], order=1)
    ps /= np.maximum(ps.sum(1)[:, None], 1e-15)
    h, w = f.data.shape
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (ps > 0)
    return sp.csc_matrix((ps[ok], ((w*y+x)[ok], np.nonzero(ok)[0])), shape=(h*w, len(p)))


def _noise(f):
    # Keep the rejection statistic on native ERR, independent of soft fit weights.
    residual = (f.data-f.bg-f.model)[f.core]
    z = residual / f.e[f.core] if f.dq_counts['downweighted'] else residual*np.sqrt(f.w[f.core])
    # Python max(1., nan) would silently turn a numerical failure into GOOD.
    if not np.isfinite(z).all():
        raise ValueError(f'{f.name}: non-finite core residual')
    return max(1., 1.4826*np.median(abs(z-np.median(z))))


def _solve_normal(C, target, name):
    rtol = 1e-7
    beta, status = cg(C, target, rtol=rtol, maxiter=150)
    if status == 0 and np.isfinite(beta).all():
        return beta
    if status != 150 or not np.isfinite(beta).all():
        raise ValueError(f'{name}: sparse fit failed (CG {status})')

    # Restart once from the last iterate, recomputing the residual. CG keeps
    # only O(n) extra storage, without sparse factorization fill-in.
    beta, retry = cg(C, target, x0=beta, rtol=rtol, maxiter=1500)
    rhs = norm(target, check_finite=False)
    rel = np.inf
    if np.isfinite(beta).all() and np.isfinite(rhs) and rhs > 0:
        rel = norm(target - C @ beta, check_finite=False) / rhs
    detail = f'CG 150, restart {retry}, relres={rel:.6e}'
    if retry != 0 or not np.isfinite(rel) or rel > rtol:
        raise ValueError(f'{name}: sparse fit failed ({detail})')
    print(f'{name}: sparse fit recovered ({detail})', flush=True)
    return beta


def _solve(f, p, move=False):
    A = _stamp(f, p)
    w = f.w.ravel()
    H = (A.T @ A.multiply(w[:, None])).tocsr()
    scale = np.sqrt(H.diagonal())
    inv = np.divide(1., scale, out=np.zeros_like(scale), where=scale > 0)
    D = sp.diags(inv)
    C = (D @ H @ D).tocsr()
    C.setdiag(1.0000001)
    target = inv*(A.T @ (w*(f.data-f.bg).ravel()))
    beta = _solve_normal(C, target, f.name)
    flux = beta*inv
    f.model = (A @ flux).reshape(f.data.shape)
    sig = _noise(f)
    coverage = A.T @ f.valid.ravel().astype(float)
    ok = (coverage >= .6) & (scale > 0)
    if move:
        num, den = [], []
        r = (f.data-f.bg-f.model).ravel()
        for dp in np.eye(2)*.005:
            g = (_stamp(f, p+dp)-_stamp(f, p-dp))*100
            num.append(ok*flux*(g.T @ (w*r))/sig**2)
            den.append(ok*flux**2*(g.power(2).T @ w)/sig**2)
        return np.array(num).T, np.array(den).T
    # Local marginalization over directly overlapping templates, not a dense
    # inverse of the entire field. The omission of indirect neighbors can
    # underestimate errors in severe blends.
    se = inv*sig
    for i in np.flatnonzero(ok):
        idx = C.indices[C.indptr[i]:C.indptr[i+1]]
        if len(idx) > 96:
            raise ValueError('Excessive local crowding')
        if len(idx) > 1:
            unit = (idx == i).astype(float)
            variance = unit @ np.linalg.solve(C[idx][:, idx].toarray(), unit)
            se[i] *= np.sqrt(variance)
    factor = f.conv*1e15*_area(f, p)
    f.flux = np.where(ok, flux*factor, np.nan)
    f.err = np.where(ok, se*factor, np.nan)
    f.coverage = coverage
    f.sigma = sig


def _peaks(frames, radius):
    n = int(np.ceil((radius+1.4)/STEP))
    y, x = np.mgrid[-n:n+1, -n:n+1]*STEP
    inside = np.hypot(x, y) <= radius+1.4
    raw = []

    def collect(num, den, threshold):
        score = num/np.sqrt(np.maximum(den, 1e-30))
        j, i = np.where(inside & (score >= threshold) & (score == nd.maximum_filter(score, 5)))
        raw.extend(zip(score[j, i], x[j, i], y[j, i]))
        if len(raw) > 250000:
            raise ValueError('Peak budget exceeded; reduce field or frame count')

    for band in sorted({f.band for f in frames}):
        top, bot = np.zeros_like(x), np.zeros_like(x)
        for f in frames:
            if f.band != band:
                continue
            k = f.ps[::4, ::4].copy()
            k /= k.sum()
            sig = _noise(f)
            # Normalize joint weights to common flux density units.
            factor = f.conv*1e15*f.audit['center_sr']
            a = nd.correlate((f.data-f.bg-f.model)*f.w, k, mode='constant')/(sig**2*factor)
            b = nd.correlate(f.w, k*k, mode='constant')/(sig*factor)**2
            mask = nd.correlate(f.valid.astype(float), k, mode='constant') >= .65
            a[~mask] = b[~mask] = 0
            num, den = np.empty_like(x), np.empty_like(x)
            for j in range(0, len(x), 48):
                sl = slice(j, j+48)
                uv = _uv(f, np.c_[x[sl].ravel(), y[sl].ravel()]).T[::-1]
                for plane, dst in ((a, num), (b, den)):
                    dst[sl] = nd.map_coordinates(plane, uv, order=1).reshape(x[sl].shape)
            collect(num, den, 6.)
            top += num
            bot += den
        collect(top, bot, 5.)
    return sorted(raw, reverse=True)


def _unique(points, scores, sep=.105):
    cells, keep = {}, []
    for i in np.argsort(-scores, kind='stable'):
        x, y = points[i]
        a, b = int(np.floor(x/sep)), int(np.floor(y/sep))
        if any((x-u)**2+(y-v)**2 < sep**2 for j in range(a-1, a+2) for k in range(b-1, b+2)
               for u, v in cells.get((j, k), ())):
            continue
        cells.setdefault((a, b), []).append((x, y))
        keep.append(i)
        if len(keep) > 15000:
            raise ValueError('Source budget exceeded; reduce radius')
    return points[sorted(keep)]


def _search(frames, radius, out, max_iterations=5):
    if type(max_iterations) is not int or not 3 <= max_iterations <= 12:
        raise ValueError('CrowdScope max_iterations must be 3..12')
    p = np.empty((0, 2))
    history = []
    for iteration in range(1, max_iterations + 1):
        raw = _peaks(frames, radius)
        before = len(p)
        if raw:
            q = np.asarray(raw)
            p = _unique(np.vstack((p, q[:, 1:])), np.r_[np.full(before, np.inf), q[:, 0]])
        if not len(p):
            raise ValueError('No significant matched-filter peaks')
        proposed = len(p)
        for _ in range(3 if iteration == 1 else 2):
            num, den = np.zeros_like(p), np.zeros_like(p)
            for f in frames:
                a, b = _solve(f, p, move=True)
                num += a
                den += b
            p += np.clip(.75*num/(den+1e-20), -.02, .02)
            p = _unique(p, den.sum(1), .095)
        for f in frames:
            f.bg = _mesh(f.data-f.model, f.clean)
            _solve(f, p)
        strength = np.zeros(len(p))
        for band in {f.band for f in frames}:
            top, bot = np.zeros(len(p)), np.zeros(len(p))
            for f in frames:
                if f.band == band:
                    strength = np.maximum(strength, np.nan_to_num(f.flux/f.err)/6.)
                    top += np.nan_to_num(f.flux/f.err**2)
                    bot += np.nan_to_num(f.err**-2)
            strength = np.maximum(strength, top/np.sqrt(np.maximum(bot, 1e-30))/5.)
        p = p[(strength >= 1) & (np.linalg.norm(p, axis=1) <= radius+1.5)]
        if not len(p):
            raise ValueError('No sources retained after joint fit')
        for f in frames:
            _solve(f, p)
            history.append(dict(iteration=iteration, file=f.name, peaks=len(raw), before=before,
                                proposed=proposed, retained=len(p), sigma=f.sigma,
                                median_bg=np.median(f.bg), rms=np.sqrt(np.mean(
                                    (f.data-f.bg-f.model)[f.core]**2))))
        if max_iterations != 5:
            print(f'CrowdScope {iteration}/{max_iterations}: retained {len(p)}, '
                  f'max noise scale {max(f.sigma for f in frames):.4f}', flush=True)
        if proposed == before == len(p) and iteration >= 3:
            break
    pd.DataFrame(history).to_csv(out/'crowd_iterations.csv', index=False)
    return p


DIAGNOSTIC_ONLY = ('POOR', 'SEVERE')


def _quality(scale):
    if not np.isfinite(scale):
        return 'INVALID'
    for limit, label in ((3., 'GOOD'), (5., 'ACCEPTABLE'), (6., 'WARNING'), (10., 'POOR')):
        if scale <= limit:
            return label
    return 'SEVERE'


def _regions(f, p, radius):
    """Native ERR units; no scale floor, soft weights or feedback into the fit."""
    y, x = np.nonzero(f.valid)
    z = (f.data-f.bg-f.model)[y, x]/f.e[y, x]
    if not np.isfinite(z).all():
        raise ValueError(f'{f.name}: non-finite normalized residual')
    xy = np.column_stack((x, y))
    scale = float(np.rad2deg(np.sqrt(f.audit['center_sr']))*3600)
    distance = np.linalg.norm(xy-_uv(f, np.zeros((1, 2))), axis=1)*scale
    core = f.core[y, x]
    # Include fitted margin sources. Nearest distance excludes every bright core.
    sn_min, inner, outer, minimum = 50., 2., 4.5, 20
    bright = (f.coverage >= .6) & (f.err > 0) & (f.flux >= sn_min*f.err)
    near = np.full(len(z), np.inf)
    if bright.any():
        near = cKDTree(_uv(f, p[bright])).query(xy, distance_upper_bound=outer+1)[0]
    masks = dict(full=np.ones(len(z), bool), core=core, center_0p5=distance <= .5,
                 center_1=distance <= 1., wing=core & (near > inner) & (near <= outer),
                 control=core & (distance > 1.) & (near > outer))
    stats = dict(pixel_scale_arcsec=scale, core_radius_arcsec=radius+.65,
                 bright_sn_min=sn_min, bright_n=int(bright.sum()), wing_inner_pix=inner,
                 wing_outer_pix=outer, mad_min_n=minimum,
                 wing_definition='core: inner < nearest fitted bright distance <= outer',
                 control_definition='core: center > 1 arcsec and outside all bright outer radii')
    for name, mask in masks.items():
        v = z[mask]
        stats[name+'_n'] = int(v.size)
        stats[name+'_mad'] = float(np.median(abs(v-np.median(v)))) if v.size >= minimum else None
    return stats


def _diagnostic_figure(name, obs, model, valid, sigma, status, residual_only=False, *,
                       sci=None, background=None, dq=None, dq2=None, err=None, dq_policy='unknown'):
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    raw = sci is not None and background is not None
    original = sci if raw else np.where(valid, obs, np.nan)
    prediction = model + background if raw else model
    mask = valid & np.isfinite(original) & np.isfinite(prediction)
    residual = np.where(mask, original - prediction, np.nan)
    norm = np.full_like(residual, np.nan)
    if err is not None:
        np.divide(residual, err, out=norm, where=mask & np.isfinite(err) & (err > 0))
    finite = original[np.isfinite(original)]
    lo, hi = np.percentile(finite, [1, 99.7]) if finite.size else (0., 1.)
    if hi <= lo:
        hi = lo + 1.

    def span(a):
        v = abs(a[np.isfinite(a)])
        return (np.percentile(v, 99) or 1.) if v.size else 1.

    r, n = span(residual), span(norm)
    labels = ['Used', 'Used WARM (1/4)', 'Excluded', 'DQ2', 'Invalid SCI/ERR', 'DNU', 'Saturated']
    colors = ['#184b46', '#65e3ad', '#9858ce', '#4f93ee', '#aaaaaa', '#ffb52d', '#d53147']
    classes = np.where(valid, 0, 2)
    flags = dq is not None and dq2 is not None
    if flags:
        classes[valid & (dq == int(pixel.WARM))] = 1
        classes[dq2 != 0] = 3
        if err is not None and raw:
            classes[~np.isfinite(sci) | ~np.isfinite(err) | (err <= 0)] = 4
        classes[(dq & int(pixel.DO_NOT_USE)) != 0] = 5
        classes[(dq & int(pixel.SATURATED)) != 0] = 6
    panels = [('Original' if raw else 'Legacy: masked Obs (sky removed)', original, 'gray', lo, hi),
              ('DQ mask' if flags else 'Legacy: DQ unavailable', classes, ListedColormap(colors), -.5, 6.5),
              ('Model (sources + sky)' if raw else 'Model (sources only)', prediction, 'gray', lo, hi),
              ('Residual', residual, 'RdBu_r', -r, r),
              ('Normalized residual' if err is not None else 'ERR unavailable', norm, 'RdBu_r', -n, n)]
    if residual_only:
        panels = panels[3:4]
    fig = Figure(figsize=(6, 5) if residual_only else (16, 4.5))
    fig.subplots_adjust(left=.015, right=.985, bottom=.18, top=.80, wspace=.045)
    noise = 'unavailable' if sigma is None else f'{sigma:.8g} ({_quality(sigma)})'
    if sigma is not None and _quality(sigma) in DIAGNOSTIC_ONLY:
        noise += ' - diagnostic only'
    note = '' if raw else ' | Raw SCI unavailable (legacy view)'
    fig.suptitle(f'UNOFFICIAL  |  {status}  |  {Path(name).stem}\n'
                 f'Core residual scale: {noise} | DQ policy: {dq_policy}{note}', fontsize=9)
    if not residual_only:
        fig.legend(handles=[Patch(color=colors[i], label=labels[i]) for i in np.unique(classes)],
                   loc='lower center', ncol=len(labels), frameon=False, fontsize=9)
    for ax, (label, image, cmap, low, high) in zip(fig.subplots(1, len(panels), squeeze=False)[0], panels):
        ax.imshow(image, origin='lower', interpolation='nearest', cmap=cmap, vmin=low, vmax=high)
        ax.set_facecolor('#878e93')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=9, pad=3)
        unit = 'Residual / ERR (unitless)' if image is norm else 'DN/s'
        ax.set_xlabel(f'{valid.sum()} / {valid.size} used' if image is classes else
                      f'{low:.3g} to {high:.3g} {unit}', fontsize=8)
    return fig


def _check_residuals(frames, out, options):
    reasons = {}
    for f in frames:
        if not np.isfinite(f.sigma):
            reasons[f.name] = f'unacceptable residual noise scale {f.sigma}'
        if not np.isfinite(f.model).all():
            reasons[f.name] = (reasons.get(f.name, '') + '; non-finite model').lstrip('; ')
    if not reasons:
        return
    message = '; '.join(f'{name}: {reason}' for name, reason in reasons.items())
    if (options or {}).get('tables_only'):
        raise ValueError(message)

    folder = out/'rejected_diagnostics'
    try:
        folder.mkdir()
        (folder/'FAILED.txt').write_text('UNOFFICIAL - run rejected\n' + message + '\n', encoding='utf-8')
    except OSError as exc:
        raise ValueError(f'{message}; cannot initialize diagnostics: {exc}') from exc
    errors = []
    for f in frames:
        failed = f.name in reasons
        status = 'FAILED FRAME' if failed else 'REJECTED RUN'
        for residual_only in ([False, True] if failed else [False]):
            path = folder/(Path(f.name).stem + ('_failed_residual.png' if residual_only else '.pdf'))
            try:
                fig = _diagnostic_figure(f.name, f.data-f.bg, f.model, f.valid, f.sigma,
                                         status, residual_only, sci=getattr(f, 'sci', None), background=f.bg,
                                         dq=getattr(f, 'dq', None), dq2=getattr(f, 'dq2', None),
                                         err=getattr(f, 'e', None),
                                         dq_policy=getattr(f, 'dq_counts', {}).get('dq_policy', 'unknown'))
                fig.savefig(path, dpi=150)
                fig.clear()
            except Exception as exc:
                # A broken plot must not hide the rejection or skip later frames.
                errors.append(f'{path.name}: {exc}')
    if errors:
        message += '; diagnostic errors: ' + '; '.join(errors)
    raise ValueError(message)


def run(paths, ra, dec, radius, out, options=None, *, dq_policy='strict', tables_only=False,
        dq_counts=None, max_iterations=5, residuals=None):
    """Fit a common sky list, with independent native-frame amplitudes.

    Center in decimal degrees, radius in arcseconds. Input paths must be
    distinct local WFI L2 files. Use a fresh output directory for each run.
    """
    paths = list(map(Path, paths))
    out = Path(out)
    if not out.is_dir() or any(out.iterdir()):
        raise ValueError('Expected an existing empty output directory')
    if not paths or not all(p.is_absolute() and p.is_file() for p in paths):
        raise ValueError('Absolute local exposure paths required')
    if len({p.stem.casefold() for p in paths}) != len(paths) or len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) != len(paths):
        raise ValueError('Duplicate exposure or output stem')
    if not np.isfinite([ra, dec, radius]).all() or not 0 < radius <= 30:
        raise ValueError('Finite coordinates and radius in (0, 30] arcsec required')
    if len(paths) > 64 or len(paths)*(2*np.ceil((radius+3)/.095)+17)**2 > 12500000:
        raise ValueError('Frame memory budget exceeded; reduce radius or split exposures')
    center = SkyCoord(ra, dec, unit='deg')
    frames = []
    for path in paths:
        try:
            with asdf.open(path, mode='r') as h:
                f = _prepare(h['roman'], path, center, radius, frames[0].sky if frames else None,
                             options, out, dq_policy)
        except Exception as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
        frames.append(f)
        if dq_counts is not None:
            dq_counts.append(dict(file=f.name, **f.dq_counts))
    pd.DataFrame([f.audit for f in frames]).to_csv(out/'crowd_frames.csv', index=False)
    p = _search(frames, radius, out, max_iterations=max_iterations)
    sky = center.spherical_offsets_by(p[:, 0]/3600*center.ra.unit, p[:, 1]/3600*center.dec.unit)
    use = center.separation(sky).arcsec <= radius
    if not use.any():
        raise ValueError('No retained sources within aperture')
    _check_residuals(frames, out, {'tables_only': True} if tables_only else options)
    ids = np.arange(1, use.sum()+1)
    tables = []
    for f in frames:
        covered = f.coverage >= .6
        if (not np.isfinite(f.coverage).all() or not np.isfinite(f.flux[covered]).all()
                or not np.isfinite(f.err[covered]).all() or (f.err[covered] <= 0).any()):
            raise ValueError(f'{f.name}: unusable photometry or non-finite statistical errors')
        quality = _quality(f.sigma)
        excluded = quality in DIAGNOSTIC_ONLY
        prefix = '!!! WARNING !!! ' if excluded or quality == 'WARNING' else ''
        print(f'{prefix}{f.name}: residual_scale={f.sigma!s} residual_quality={quality}'
              + (' (diagnostic only)' if excluded else ''), flush=True)
        qa = dict(residual_scale=float(f.sigma), residual_quality=quality, **_regions(f, p, radius))
        f.audit.update(qa)
        if residuals is not None:
            residuals.append(dict(file=f.name, band=f.band, **qa))
        obs = np.where(f.valid, f.data-f.bg, np.nan)
        np.savez(out/(Path(f.name).stem+'.npz'), obs=obs, model=f.model, valid=f.valid,
                 **{k: np.nan if v is None else v for k, v in qa.items()},
                 sci=f.sci, dq=f.dq, dq2=f.dq2, sigma=f.sigma, weight=f.w, **f.dq_counts,
                 x0=f.start[0], y0=f.start[1], background=f.bg, psf=f.ps, core=f.core,
                 coef=f.coef, shift=f.shift, err=f.e, conv=f.conv, start_time=f.time)
        tables.append(pd.DataFrame(dict(source_id=ids, ra=sky.ra.deg[use], dec=sky.dec.deg[use],
                                        file=f.name, band=f.band, flux_njy=f.flux[use], err_njy=f.err[use],
                                        residual_scale=f.sigma, residual_quality=quality,
                                        flag=np.where(covered[use], 'RESIDUAL_'+quality if excluded else 'OK',
                                                      'LOW_COVERAGE'))))
    pd.DataFrame([f.audit for f in frames]).to_csv(out/'crowd_frames.csv', index=False)
    # The caller persists even a diagnostic-only table before failing the run.
    return pd.concat(tables, ignore_index=True)
