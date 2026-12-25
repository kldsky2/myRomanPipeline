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
from astropy.coordinates import SkyCoord
from scipy import ndimage as nd, sparse as sp
from scipy.interpolate import RegularGridInterpolator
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


def _prepare(a, path, center, radius, ref, options=None, destination=None):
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
    good = (a.dq[sl] == 0) & (a.dq2[sl] == 0) & np.isfinite(im+err) & (err > 0)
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
    valid = good[cut].copy()
    if valid.mean() < .45:
        raise ValueError('Less than 45 percent usable cutout')
    data = np.where(valid, im[cut], 0.)
    weight = np.where(valid, np.where(valid, err[cut], 1.)**-2, 0.)
    f = SimpleNamespace(name=path.name, band=band, conv=conv, shift=shift, start=start,
                        ps=ps, data=data, w=weight, valid=valid, sky=sky+shift,
                        e=err[cut].copy(), time=str(t.exposure.start_time))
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
    f.bg = _mesh(data, valid)
    f.model = np.zeros_like(data)
    f.audit = dict(file=f.name, band=band, psf_stars=nstar, matches=nm, median_arcsec=scatter,
                   east_arcsec=shift[0], north_arcsec=shift[1], valid_fraction=valid.mean(),
                   max_wcs_pix=defect, conversion_megajanskys=conv, center_sr=area,
                   nominal_sr=t.photometry.get('pixel_area'), template_radius_pix=4.5)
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
    z = (f.data-f.bg-f.model)[f.core]*np.sqrt(f.w[f.core])
    return max(1., 1.4826*np.median(abs(z-np.median(z))))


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
    beta, status = cg(C, target, rtol=1e-7, maxiter=150)
    if status or not np.isfinite(beta).all():
        raise ValueError(f'{f.name}: sparse fit failed (CG {status})')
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


def _search(frames, radius, out):
    p = np.empty((0, 2))
    history = []
    for iteration in range(1, 6):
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
            f.bg = _mesh(f.data-f.model, f.valid)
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
        if proposed == before == len(p) and iteration >= 3:
            break
    pd.DataFrame(history).to_csv(out/'crowd_iterations.csv', index=False)
    return p


def run(paths, ra, dec, radius, out, options=None):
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
                f = _prepare(h['roman'], path, center, radius, frames[0].sky if frames else None, options, out)
        except Exception as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
        frames.append(f)
    pd.DataFrame([f.audit for f in frames]).to_csv(out/'crowd_frames.csv', index=False)
    p = _search(frames, radius, out)
    sky = center.spherical_offsets_by(p[:, 0]/3600*center.ra.unit, p[:, 1]/3600*center.dec.unit)
    use = center.separation(sky).arcsec <= radius
    if not use.any():
        raise ValueError('No retained sources within aperture')
    ids = np.arange(1, use.sum()+1)
    tables = []
    for f in frames:
        obs = np.where(f.valid, f.data-f.bg, np.nan)
        if not np.isfinite(f.model).all() or not np.isfinite(f.sigma) or f.sigma > 5:
            raise ValueError(f'{f.name}: unacceptable residual noise scale {f.sigma}')
        np.savez(out/(Path(f.name).stem+'.npz'), obs=obs, model=f.model, valid=f.valid,
                 x0=f.start[0], y0=f.start[1], background=f.bg, psf=f.ps, core=f.core,
                 coef=f.coef, shift=f.shift, err=f.e, conv=f.conv, start_time=f.time)
        tables.append(pd.DataFrame(dict(source_id=ids, ra=sky.ra.deg[use], dec=sky.dec.deg[use],
                                        file=f.name, band=f.band, flux_njy=f.flux[use], err_njy=f.err[use],
                                        flag=np.where(f.coverage[use] >= .6, 'OK', 'LOW_COVERAGE'))))
    result = pd.concat(tables, ignore_index=True)
    ok = result.flag == 'OK'
    if not ok.any() or not np.isfinite(result.loc[ok, ['flux_njy', 'err_njy']]).all().all() or not (result.err_njy[ok] > 0).all():
        raise ValueError('Unusable photometry or non-finite statistical errors')
    return result
