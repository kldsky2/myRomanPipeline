"""Offline native WFI morphology checks, never a photometry or detection product.

Coordinates are zero-based; MJD is UTC exposure start. NPZ image is native SCI
minus local sky (raw if no sky), mask=True excludes a pixel. Only control stars
are shifted. Model and residual are NaN when unavailable. diagnostic_snr is a
signed 3-pixel aperture contrast with independent ERR and median sky noise;
it ignores crowding, correlations and selection. No status grants science use.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.stats import mad_std, sigma_clip
from scipy.ndimage import maximum_filter, shift
from scipy.spatial import cKDTree

import roman_target
from roman_l2 import NAME


COLUMNS = ('id file role mjd detector x y status diagnostic_snr controls psf_flag stamp '
           'band reason quality_unknown_or_bad engineering_quality data_problem truncated '
           'unit has_dq2 dq_or dq2_or masked saturated sky sky_rms nsky centroid_dx centroid_dy '
           'offset_px concentration control_concentration control_mad residual_fraction error').split()
HALF = 12
Y, X = np.mgrid[-HALF:HALF+1, -HALF:HALF+1]
R = np.hypot(X, Y)
MIN_CONTROLS = 5


def _sky(image, mask, radius):
    annulus = image[(radius >= 8) & (radius <= 12) & ~mask]
    clean = sigma_clip(annulus, sigma=3, maxiters=5, masked=False)
    if clean.size < 100:
        return np.nan, np.nan, clean.size
    return float(np.median(clean)), float(mad_std(clean)), clean.size


def _shape(z, r, dx, dy):
    weights = np.where(r <= 3, np.maximum(z, 0), 0)
    total = weights.sum()
    if total <= 0:
        return np.nan, np.nan, np.nan
    return ((weights*dx).sum()/total, (weights*dy).sum()/total,
            weights[r <= 1.5].sum()/total)


def _controls(image, err, bad, x, y):
    """Nearby clean compact peaks; exclude close neighbours and sharp spikes."""
    good = ~bad
    if not good.any():
        return [], []
    sky = np.median(image[good])
    noise = np.maximum(err, mad_std(image[good]))
    clean = np.where(good, image, -np.inf)
    j, i = np.nonzero(good & (clean == maximum_filter(clean, 3)) & (clean > sky+5*noise))
    if not len(i):
        return [], []
    distance = np.hypot(i-x, j-y)
    nearest = cKDTree(np.c_[i, j]).query(np.c_[i, j], k=2)[0][:, 1]
    stamps, concentrations = [], []
    for k in np.argsort(distance):
        a, b = i[k], j[k]
        if not (16 <= distance[k] <= 128 and nearest[k] > 8):
            continue
        if min(a, b, image.shape[1]-1-a, image.shape[0]-1-b) < HALF:
            continue
        if image[b, a] < sky+12*noise[b, a]:
            continue
        sl = np.s_[b-HALF:b+HALF+1, a-HALF:a+HALF+1]
        mask = bad[sl]
        if mask[R <= 5].any():
            continue
        bg, rms, _ = _sky(image[sl], mask, R)
        z = image[sl]-bg
        if not np.isfinite(bg) or z[HALF, HALF] < 12*max(rms, err[b, a]):
            continue
        cx, cy, concentration = _shape(z, R, X, Y)
        total = z[R <= 3].sum()
        if not (np.hypot(cx, cy) < .8 and .45 < concentration < .99 and
                total > 0 and .08 < z[HALF, HALF]/total < .7):
            continue
        # Interpolate clean pixels only; discard wings contaminated by masks.
        aligned = shift(np.where(mask, np.nan, z), (y-round(y)-cy, x-round(x)-cx),
                        order=1, mode='constant', cval=np.nan)
        r = np.hypot(X+round(x)-x, Y+round(y)-y)
        norm = aligned[r <= 3].sum()
        if np.isfinite(norm) and norm > 0:
            stamps.append(aligned/norm)
            concentrations.append(_shape(aligned, r, X, Y)[2])
        if len(stamps) == 16:
            break
    return stamps, concentrations


def _measure(planes, x, y, row):
    from roman_datamodels.dqflags import pixel
    ix, iy = round(x), round(y)
    left, bottom = max(ix-141, 0), max(iy-141, 0)
    cut = np.s_[bottom:iy+142, left:ix+142]
    sci, err, dq, *extra = [np.asarray(p[cut]) for p in planes]
    dq2 = extra[0] if extra else np.zeros_like(dq)
    bad = (dq != 0) | (dq2 != 0) | ~np.isfinite(sci) | ~np.isfinite(err) | (err <= 0)
    j, i = Y+iy-bottom, X+ix-left
    inside = (j >= 0) & (i >= 0) & (j < sci.shape[0]) & (i < sci.shape[1])
    sl = (j[inside], i[inside])
    image = np.full(X.shape, np.nan)
    mask = np.ones(X.shape, bool)
    image[inside], mask[inside] = sci[sl], bad[sl]
    dx, dy = X+ix-x, Y+iy-y
    r = np.hypot(dx, dy)
    core, ap = r < 8, r <= 3
    idx = (j[core & inside], i[core & inside])
    sat = np.count_nonzero(dq[idx] & int(pixel.SATURATED.value))
    bg, rms, n = _sky(image, mask, r)
    row.update(sky=bg, sky_rms=rms, nsky=n, saturated=sat, masked=mask[core].sum(),
               dq_or=int(np.bitwise_or.reduce(dq[idx])), dq2_or=int(np.bitwise_or.reduce(dq2[idx])))
    if np.isfinite(bg):
        image -= bg
    model = np.full_like(image, np.nan)
    arrays = dict(image=image, mask=mask, model=model, residual=model.copy())
    if sat:
        row['status'] = 'SATURATED'
    elif not inside.all():
        row['status'] = 'EDGE'
    elif mask[ap].any() or mask[core].mean() > .1:
        row['status'] = 'MASK'
    elif not np.isfinite(bg):
        row['status'] = 'NO_SKY'
    else:
        row['status'] = 'HOLD' if row['reason'] else 'DIAGNOSTIC'
        sigma = err[j[ap], i[ap]].astype(float)
        noise = np.sqrt(np.sum(sigma**2) + (1.253*rms*ap.sum())**2/n)
        cx, cy, concentration = _shape(image, r, dx, dy)
        row.update(diagnostic_snr=image[ap].sum()/noise, centroid_dx=cx, centroid_dy=cy,
                   offset_px=np.hypot(cx, cy), concentration=concentration)
        stars, conc = _controls(sci, err, bad, x-left, y-bottom)
        row['controls'] = len(stars)
        if len(stars) < MIN_CONTROLS:
            row['psf_flag'] = 'INSUFFICIENT_CONTROLS'
            return arrays
        row.update(control_concentration=np.median(conc), control_mad=mad_std(conc))
        template = np.ma.median(np.ma.masked_invalid(stars), axis=0).filled(np.nan)
        template[np.isfinite(stars).sum(axis=0) < MIN_CONTROLS] = np.nan
        p = template[ap]/sigma
        if not np.isfinite(p).all() or not p.dot(p) > 0:
            row['psf_flag'] = 'INVALID_TEMPLATE'
            return arrays
        amplitude = p.dot(image[ap]/sigma)/p.dot(p)
        if amplitude <= 0:
            row['psf_flag'] = 'NONPOSITIVE_FIT'
            return arrays
        model[:] = template*amplitude
        residual = np.where(mask, np.nan, image-model)
        arrays['residual'] = residual
        row.update(psf_flag='FITTED', residual_fraction=np.linalg.norm(residual[ap])/
                   np.linalg.norm(image[ap]))
    return arrays


def inspect(local, selected, meta, out) -> pd.DataFrame:
    """One row per candidate and distinct local exposure/SCA, including misses."""
    from roman_datamodels import datamodels
    band = meta['band'].upper()
    pair = [Path(p).name for p in meta['settings']['pair']]
    if len(set(pair)) != 2 or len(pair) != 2:
        raise ValueError('Expected two distinct pair filenames')
    roles = dict(zip(pair, 'AB'))
    if selected.id.duplicated().any() or selected.id.isna().any():
        raise ValueError('Missing or duplicate candidate ID')
    sky = SkyCoord(selected.ra.to_numpy(float), selected.dec.to_numpy(float), unit='deg')
    if not np.isfinite(sky.cartesian.xyz.value).all():
        raise ValueError('Nonfinite coordinates')
    paths = sorted({p.resolve() for p in Path(local).rglob('*_cal.asdf') if p.is_file()},
                   key=lambda p: (p.name not in roles, p))
    rows, seen, files = [], {}, set()
    dest = Path(out)/'native_stamps'
    dest.mkdir()
    for index, path in enumerate(paths):
        match = NAME.fullmatch(path.name.lower())
        if match and match[2].upper() != band:
            continue
        role = roles.get(path.name, 'OTHER')
        with datamodels.open(path, memmap=False) as dm:
            if str(dm.meta.instrument.optical_element).upper() != band:
                continue
            info = dict(file=str(path), band=band, role=role, stamp='', controls=0,
                        psf_flag='UNAVAILABLE', error='')
            planes = roman_target.frame(dm, info)
            info['quality_unknown_or_bad'] = 'quality_unknown_or_bad' in info['reason']
            identity = (info['detector'], info['mjd'])
            if identity in seen:
                if role != 'OTHER' and seen[identity] != role:
                    raise ValueError('Pair is not independent')
                continue
            if path.name in files:
                raise ValueError(f'Ambiguous exposure filename: {path.name}')
            files.add(path.name)
            seen[identity] = role
            wcs = dm.meta.wcs
            ny, nx = planes[0].shape
            for k, (key, point) in enumerate(zip(selected.id, sky)):
                row = dict(info, id=key)
                rows.append(row)
                try:
                    x, y = map(float, wcs.invert(point.ra.deg, point.dec.deg, with_bounding_box=False))
                    row.update(x=x, y=y)
                    if not np.isfinite([x, y]).all():
                        raise ValueError('Nonfinite WCS inverse')
                    if not (0 <= x <= nx-1 and 0 <= y <= ny-1):
                        row['status'] = 'NO_COVERAGE'
                        continue
                    world = SkyCoord(*wcs(x, y, with_bounding_box=False), unit='deg')
                    if not point.separation(world).arcsec < .01:
                        raise ValueError('WCS roundtrip failed')
                except Exception as exc:
                    row.update(status='WCS_ERROR', error=str(exc))
                    continue
                arrays = _measure(planes, x, y, row)
                name = dest/f'{index:05d}_{k:06d}.npz'
                with name.open('xb') as stream:
                    np.savez_compressed(stream, **arrays)
                row['stamp'] = str(name.relative_to(out))
    if not seen:
        raise ValueError(f'No local {band} cal exposures')
    return pd.DataFrame(rows, columns=COLUMNS)
