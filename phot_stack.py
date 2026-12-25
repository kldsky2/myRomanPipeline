"""Registered CrowdScope display stamps. Use origin='lower', 0.04 arcsec/pixel.

Field (background removed), clean and residual are native DN/s. The PSF is
for unit native amplitude, not renormalized after masking or interpolation.
Weights propagate independent native ERR pixels, not inter-pixel covariance.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

if __package__:
    from . import phot_crowd as crowd
else:
    import phot_crowd as crowd


_open_keys = {'coef', 'shift', 'err', 'conv'}
_y, _x = np.mgrid[-16:17, -16:17]
_offsets = np.stack((-_x, _y), axis=-1)*.04


def _legacy(f, z, row, center, audit):
    """Recover the original inverse WCS nodes even for detector-edge crops."""
    path = Path(row.path)
    if not path.is_absolute() or path.name != row.file or not path.is_file():
        raise FileNotFoundError(f'Legacy stack needs local L2: {path}')
    f.shift = np.array([audit.east_arcsec, audit.north_arcsec])
    start = np.array([int(z['x0']), int(z['y0'])])
    end = start + f.data.shape[::-1]
    sl = np.s_[start[1]:end[1], start[0]:end[0]]
    with crowd.asdf.open(path, mode='r') as handle:
        a = handle['roman']
        if str(a.meta.instrument.optical_element) != row.band:
            raise ValueError(f'{path}: band mismatch')
        f.conv = float(a.meta.photometry.conversion_megajanskys)
        im = np.array(a.data[sl], float)
        f.err = np.array(a.err[sl], float)
        mask = ((a.dq[sl] == 0) & (a.dq2[sl] == 0) & np.isfinite(im+f.err) & (f.err > 0))
        if not np.array_equal(mask, f.valid) or not np.array_equal(
                (im-z['background'])[mask], f.data[mask]):
            raise ValueError(f'{path}: cutout or mask mismatch')
        wcs = a.meta.wcs
        c = np.rint(wcs.invert(center.ra.deg, center.dec.deg)).astype(int)
        half = max((c-start).max(), (end-1-c).max())
        if not (np.array_equal(start, np.maximum(c-half, 0)) and
                np.array_equal(end, np.minimum(c+half+1, a.data.shape[::-1]))):
            raise ValueError(f'{path}: incorrect center')
        for n in (13, 12):
            nodes = np.linspace(-half, half, n)
            pix = np.array(np.meshgrid(nodes, nodes)).reshape(2, -1).T+c
            sky = SkyCoord(*wcs(*pix.T, with_bounding_box=False), unit='deg')
            p = np.column_stack([v.arcsec for v in center.spherical_offsets_to(sky)])
            if n == 13:
                f.coef = np.linalg.lstsq(crowd._basis(p), pix-start, rcond=None)[0]
            elif not np.linalg.norm(crowd._uv(f, p+f.shift)+start-pix, axis=1).max() <= .025:
                raise ValueError(f'{path}: excessive WCS error')


def _frame(root, row, center, audit):
    with np.load(root/(Path(row.file).stem+'.npz'), allow_pickle=False) as z:
        f = SimpleNamespace(data=z['obs'], model=z['model'], valid=z['valid'], ps=z['psf'])
        if _open_keys <= set(z.files):
            f.coef, f.shift, f.err, f.conv = z['coef'], z['shift'], z['err'], float(z['conv'])
        else:
            if audit is None:
                raise ValueError('Legacy registration requires crowd_frames.csv')
            _legacy(f, z, row, center, audit)
    if (f.data.ndim != 2 or f.valid.dtype != bool or not f.valid.any() or
            any(a.shape != f.data.shape for a in (f.model, f.err, f.valid)) or
            not np.array_equal(np.isfinite(f.data), f.valid) or
            not np.isfinite(f.model).all() or not np.isfinite(f.err[f.valid]).all() or
            not (f.err[f.valid] > 0).all() or f.ps.shape != (41, 41) or
            not (f.ps >= 0).all() or not np.isclose(f.ps.sum(), 16) or
            f.coef.shape != (10, 2) or f.shift.shape != (2,) or
            not np.isfinite(f.coef).all() or not np.isfinite(f.shift).all() or
            not 0 < f.conv < np.inf):
        raise ValueError(f'{row.file}: invalid image, mask, PSF or calibration')
    if audit is not None and (audit.band != row.band or
            not np.allclose(f.shift, [audit.east_arcsec, audit.north_arcsec], atol=1e-10, rtol=0) or
            not np.isclose(f.conv, audit.conversion_megajanskys, atol=0) or
            not np.isclose(f.valid.mean(), audit.valid_fraction) or
            not np.isclose(crowd._area(f, np.zeros((1, 2)))[0], audit.center_sr, atol=0)):
        raise ValueError(f'{row.file}: frame metadata mismatch')
    return f


def _sample(f, p, flux):
    # Reuse the fitter's phase, finite support and pre-clipping normalization.
    stamps = crowd._stamp(f, p)
    factor = f.conv*1e15*crowd._area(f, p)
    if not np.all((factor > 0) & np.isfinite(factor)):
        raise ValueError('Invalid local flux conversion')
    amp = (flux/factor)[:, None, None]
    sky = p[:, None, None, :]+_offsets
    uv = crowd._uv(f, sky.reshape(-1, 2)).reshape(sky.shape)
    if not np.isfinite(uv).all():
        raise ValueError('Invalid grid coordinates')
    x, y = np.moveaxis(np.floor(uv).astype(int), -1, 0)
    dx, dy = np.moveaxis(uv, -1, 0)-[x, y]
    h, w = f.data.shape
    good = np.ones(x.shape, bool)
    var = np.zeros(x.shape)
    field, residual, psf = np.zeros((3,)+x.shape)
    src = np.broadcast_to(np.arange(len(p))[:, None, None], x.shape)
    for i, wx in ((x, 1-dx), (x+1, dx)):
        for j, wy in ((y, 1-dy), (y+1, dy)):
            a = wx*wy
            inside = (i >= 0) & (i < w) & (j >= 0) & (j < h)
            valid = inside & f.valid[j.clip(0, h-1), i.clip(0, w-1)]
            good &= valid | (a == 0)
            use = valid & (a > 0)
            if not use.any():
                continue
            ij = j[use], i[use]
            coeff = a[use]
            var[use] += (coeff*f.err[ij])**2
            field[use] += coeff*f.data[ij]
            residual[use] += coeff*(f.data[ij]-f.model[ij])
            response = stamps[ij[0]*w+ij[1], src[use]]
            psf[use] += coeff*np.asarray(response).ravel()
    if not np.all((var[good] > 0) & np.isfinite(var[good])):
        raise ValueError('Invalid propagated variance')
    weight = np.divide(1., var, out=np.zeros_like(var), where=good)
    return np.stack((field, residual+amp*psf, residual, psf)), weight


def build(out, ra, dec, ids, dest, capture=None):
    """Return and save stamps ordered by selected ID and sorted filter name."""
    out, dest = Path(out), Path(dest)
    if not dest.is_dir() or (dest/'stack.npz').exists():
        raise ValueError('Expected an existing empty destination')
    root = out/'crowdscope'
    ids = list(ids)
    if len(set(ids)) != len(ids) or not all(isinstance(k, str) and k for k in ids):
        raise ValueError('Expected distinct string IDs')
    def read(path):
        return pd.read_csv(path, dtype={'source_id': str}, float_precision='round_trip')
    frames = read(out/'inputs.csv')
    cat = read(out/'catalog.csv').set_index('source_id', verify_integrity=True).loc[ids]
    phot = read(root/'photometry.csv').set_index(['file', 'source_id'], verify_integrity=True)
    if (frames.empty or any(Path(s).name != s for s in frames.file) or
            len({Path(s).stem.casefold() for s in frames.file}) != len(frames) or
            set(frames.file) != set(phot.index.get_level_values('file'))):
        raise ValueError('Inconsistent exposure list')
    audit_path = root/'crowd_frames.csv'
    audit = read(audit_path).set_index('file', verify_integrity=True) if audit_path.exists() else None
    center = SkyCoord(ra, dec, unit='deg')
    sky = SkyCoord(cat.ra.to_numpy(), cat.dec.to_numpy(), unit='deg')
    p = np.column_stack([v.arcsec for v in center.spherical_offsets_to(sky)])
    if not np.isfinite(p).all() or ('distance_arcsec' in cat and not np.allclose(
            center.separation(sky).arcsec, cat.distance_arcsec, rtol=0, atol=1e-6)):
        raise ValueError('Inconsistent catalog center or positions')
    bands = sorted(set(frames.band))
    shape = (len(ids), len(bands), 33, 33)
    weight = np.zeros(shape)
    count = np.zeros(shape, dtype=np.uint32)
    sums = np.zeros((4,)+shape)
    for row in frames.itertuples(index=False):
        b = bands.index(row.band)
        t = phot.loc[row.file].loc[ids]
        if not (t.band == row.band).all() or not np.allclose(
                t[['ra', 'dec']], cat[['ra', 'dec']], rtol=0, atol=1e-10):
            raise ValueError(f'{row.file}: photometry key or coordinate mismatch')
        f = _frame(root, row, center, None if audit is None else audit.loc[row.file])
        if capture is not None:
            capture(row, f, p, root)
        ok = (t.flag == 'OK').to_numpy()
        if not np.isfinite(t.loc[ok, ['flux_njy', 'err_njy']]).all().all() or not (t.err_njy[ok] > 0).all():
            raise ValueError(f'{row.file}: invalid unflagged flux or uncertainty')
        for chunk in range(0, len(ids), 64):
            k = np.flatnonzero(ok[chunk:chunk+64])+chunk
            if not len(k):
                continue
            images, w = _sample(f, p[k], t.flux_njy.to_numpy()[k])
            sums[:, k, b] += images*w
            weight[k, b] += w
            count[k, b] += w > 0
    covered = weight > 0
    sums[:, ~covered] = np.nan
    np.divide(sums, weight, out=sums, where=covered)
    if (not np.array_equal(covered, count > 0) or not np.isfinite(weight).all() or
            not np.isfinite(sums[:, covered]).all()):
        raise ValueError('Inconsistent stack coverage')
    result = dict(field=sums[0], clean=sums[1], residual=sums[2], psf=sums[3],
                  weight=weight, count=count, ids=np.asarray(ids, str), bands=np.asarray(bands, str))
    with (dest/'stack.npz').open('xb') as stream:
        np.savez(stream, **result)
    return result
