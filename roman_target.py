"""Offline fixed-ICRS follow-up on native WFI L2 pixels, not DIA or total flux."""
import argparse
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
import re
import sys

import numpy as np

import roman_coord as coord
import roman_forced as forced
from roman_detector import offline, report
from roman_l2 import units


COLUMNS = ('id band mjd flux_njy err_njy status file stamp reason detector engineering_quality '
           'data_problem truncated seconds pipeline context steps flux_step explicit_units unit unit_basis '
           'conversion_megajanskys area_sr njy_per_unit x y residual_arcsec edge_px dq_or dq2_or '
           'has_dq2 saturated masked sky sky_err nsky snr stamp_error psf_status psf_njy psf_err_njy chi2_red').split()
STEPS = 'assign_wcs dq_init saturation linearity dark ramp_fit flat_field photom'.split()
AP = argparse.Namespace(radius=3., sky=(8., 12.), fit=3, ee=None, psf_ee=None, sigma=5.)
SCALE = .11
HALF = 20


def number(key):
    if not re.fullmatch(r'[Dd][0-9]+', key) or int(key[1:]) == 0:
        raise ValueError('Expected a positive D identifier: '+key)
    return int(key[1:])


def candidates(a):
    if a.difference is None:
        if len(a.coords) != 2 or a.sources or a.top is not None:
            raise ValueError('Supply RA DEC or --difference DIR with --sources or --top')
        ra, dec = coord.validate(*map(coord.coordinate_float, a.coords))
        return [dict(id='T00001', ra=ra, dec=dec)], dict(mode='ICRS')
    if a.coords or not (a.sources or (a.top is not None and a.top > 0)):
        raise ValueError('--difference requires --sources or positive --top, without coordinates')
    path = (Path(a.difference)/'Rank.csv').resolve(strict=True)
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    keys = reader.fieldnames or []
    if not {'id','ra','dec'} <= set(keys) or len(set(keys)) != len(keys):
        raise ValueError('Rank.csv requires distinct columns including id,ra,dec')
    index = {}
    for i, row in enumerate(reader, 1):
        if None in row or None in row.values():
            raise ValueError(f'Malformed rank row {i}')
        n = number(row['id'])
        if n in index:
            raise ValueError('Ambiguous rank ID: '+row['id'])
        index[n] = i, row
    ids = list(map(number, a.sources)) if a.sources else list(index)[:a.top]
    if not ids or len(set(ids)) != len(ids) or set(ids)-index.keys():
        raise ValueError('Empty selection, repeated or missing rank IDs')
    rows = [index[n][1] for n in ids]
    for r in rows:
        coord.validate(r['ra'], r['dec'])
    return rows, dict(mode='difference', rank=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                      rank_rows=[index[n][0] for n in ids])


def frame(dm, info):
    m = dm.meta
    e = m.exposure
    info.update(detector=str(m.instrument.detector), engineering_quality=str(e.get('engineering_quality')),
                data_problem=str(e.get('data_problem', 'MISSING')), truncated=str(e.get('truncated')),
                pipeline=str(m.get('calibration_software_version')), context=str(m.ref_file.get('crds', {}).get('context')),
                steps=';'.join(k+':'+str(m.cal_step.get(k)) for k in STEPS))
    if not (type(dm).__name__ == 'ImageModel' and str(m.product_type).lower() == 'l2' and
            m.instrument.name == 'WFI' and e.type == 'WFI_IMAGE' and info['band'] in coord.FILTERS):
        raise ValueError('Expected WFI imaging L2 ImageModel')
    info.update(mjd=float(e.start_time.utc.mjd), seconds=float(e.effective_exposure_time))
    if not all(np.isfinite(info[k]) and info[k] > 0 for k in ('mjd','seconds')):
        raise ValueError('Invalid exposure time')
    units(dm, info)
    factor = 1. if info['flux_step'] == 'COMPLETE' else float(m.photometry.conversion_megajanskys)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Invalid photometric conversion')
    info['conversion_megajanskys'] = factor
    q2 = getattr(dm, 'dq2', None)
    info['has_dq2'] = q2 is not None
    planes = [dm.data, dm.err, dm.dq] + ([] if q2 is None else [q2])
    if (len(dm.data.shape) != 2 or any(p.shape != dm.data.shape for p in planes) or
            any(q.dtype.kind != 'u' for q in planes[2:])):
        raise ValueError('Invalid SCI/ERR/DQ planes')
    flags = [k for k in STEPS if m.cal_step.get(k) != 'COMPLETE']
    if e.get('engineering_quality') != 'OK' or e.get('data_problem', 'MISSING') is not None or e.get('truncated') != False:
        flags.append('quality_unknown_or_bad')
    info['reason'] = ';'.join(flags)
    return planes


def stamp(wcs, sky, z, x0, y0, out, name):
    """Display only: invert an east-left, north-up (origin=lower) sky grid."""
    from astropy import units as u
    from scipy.ndimage import map_coordinates
    v, h = np.mgrid[-HALF:HALF+1, -HALF:HALF+1]
    grid = sky.spherical_offsets_by(-h*SCALE*u.arcsec, v*SCALE*u.arcsec)
    x, y = wcs.invert(grid.ra.deg, grid.dec.deg, with_bounding_box=False)
    image = map_coordinates(z, [y-y0, x-x0], order=1, mode='constant', cval=np.nan)
    if not np.isfinite(image).any():
        raise ValueError('No valid stamp pixels')
    np.save(out/name, image.astype('f4'), allow_pickle=False)
    return name


def measure(dm, planes, row, sky, out, name, model):
    from astropy.coordinates import SkyCoord
    from roman_datamodels.dqflags import pixel
    wcs = dm.meta.wcs
    x, y = map(float, wcs.invert(sky.ra.deg, sky.dec.deg, with_bounding_box=False))
    ny, nx = dm.data.shape
    if not (0 <= x < nx and 0 <= y < ny):
        row['status'] = 'NO_COVERAGE'
        return
    row.update(x=x, y=y, edge_px=min(x, y, nx-1-x, ny-1-y))
    # Local tangent plane, including rotation, distortion and RA wrap.
    wx, wy = wcs(x+np.array([0,.5,-.5,0,0]), y+np.array([0,0,0,.5,-.5]), with_bounding_box=False)
    world = SkyCoord(wx, wy, unit='deg')
    row['residual_arcsec'] = float(sky.separation(world[0]).arcsec)
    offsets = np.array([v.rad for v in world[0].spherical_offsets_to(world)])
    area = abs(np.linalg.det(offsets[:, [1,3]]-offsets[:, [2,4]]))
    scale = area*1.e15*row['conversion_megajanskys']
    if not (row['residual_arcsec'] < .01 and np.isfinite(scale) and scale > 0):
        raise ValueError('Invalid WCS roundtrip or local Jacobian')
    row.update(area_sr=area, njy_per_unit=scale)
    x0, y0 = max(0, int(x)-34), max(0, int(y)-34)
    cut = np.s_[y0:int(y)+36, x0:int(x)+36]
    d, err, dq, *extra = [np.asarray(p[cut]) for p in planes]
    dq2 = extra[0] if extra else np.zeros_like(dq)
    bad = (dq != 0) | (dq2 != 0) | ~np.isfinite(d) | ~np.isfinite(err) | (err <= 0)
    xx, yy = x-x0, y-y0
    j, i = np.indices(d.shape)
    radius = np.hypot(i-xx, j-yy)
    core = radius < AP.sky[0]
    sat = (dq[core] & int(pixel.SATURATED.value)) != 0
    row.update(saturated=int(sat.sum()), masked=int(bad[core].sum()),
               dq_or=int(np.bitwise_or.reduce(dq[core])), dq2_or=int(np.bitwise_or.reduce(dq2[core])))
    result = forced.measure((d, err, bad), xx, yy, None, None, AP)
    status = result['status']
    if sat.any(): status = 'SATURATED'
    elif status == 'OK' and row['reason']: status = 'HOLD'
    elif status == 'OK' and bad[core].mean() > .1: status = 'MASK'
    row['status'] = status
    if 'sky' in result:
        row.update({k:result[k] for k in ('sky', 'sky_err', 'nsky')})
    else:
        # A rejected aperture can still have a useful masked diagnostic image.
        from astropy.stats import sigma_clip
        annulus = (radius >= AP.sky[0]) & (radius <= AP.sky[1]) & ~bad
        sample = sigma_clip(d[annulus].astype(float), sigma=3, maxiters=5).compressed()
        row['nsky'] = len(sample)
        if len(sample) < 20:
            row['stamp_error'] = 'Insufficient sky'
            return
        row['sky'] = float(np.median(sample))
    try:
        z = np.where(bad, np.nan, d.astype(float)-row['sky'])*scale
        row['stamp'] = stamp(wcs, sky, z, x0, y0, out, name)
    except OSError:
        raise
    except Exception as exc:
        row['stamp_error'] = str(exc)
    if status != 'OK':
        return
    ap = result['aperture']
    flux, error = ap['flux']*scale, ap['err']*scale
    if not np.isfinite([flux, error]).all() or error <= 0:
        raise ValueError('Invalid scaled aperture measurement')
    row.update(status='PASS', flux_njy=flux, err_njy=error, snr=ap['snr'])
    if model is not None:
        try:
            fit = forced.measure((d, err, bad), xx, yy, model, None, AP)
            row['psf_status'] = fit['status']
            if fit['status'] == 'OK':
                row.update(psf_njy=fit['psf']['flux']*scale, psf_err_njy=fit['psf']['err']*scale,
                           chi2_red=fit['chi2_red'])
        except Exception as exc:
            row['psf_status'] = 'ERROR: '+str(exc)


def exposure(path, index, targets, a, out):
    import roman_datamodels as rdm
    info = dict(file=str(path), band='UNKNOWN')
    rows = []
    reading = True
    try:
        with rdm.open(str(path)) as dm:
            info['band'] = str(dm.meta.instrument.optical_element).upper()
            if a.filters and info['band'] not in a.filters:
                return []
            planes = frame(dm, info)
            reading = False
            model = None
            if a.psf:
                try:
                    model = forced.kernel(a.psf, info)
                except Exception as exc:
                    info['psf_status'] = 'ERROR: '+str(exc)
            for key, sky in targets:
                row = dict(info, id=key)
                try:
                    measure(dm, planes, row, sky, out, f'stamps/{key}_{index:06d}.npy', model)
                except OSError:
                    raise
                except Exception as exc:
                    row.update(status='ERROR', reason=f'{type(exc).__name__}: {exc}')
                rows.append(row)
    except Exception as exc:
        if not reading:
            raise
        rows = [dict(info, id=key, status='FRAME_ERROR', reason=f'{type(exc).__name__}: {exc}') for key, _ in targets]
    return rows


def run(a):
    from astropy.coordinates import SkyCoord
    selected, origin = candidates(a)
    targets = [(r['id'], SkyCoord(float(r['ra']), float(r['dec']), unit='deg')) for r in selected]
    root = Path(a.local).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('--local must be an L2 directory')
    files = sorted({p.resolve() for p in root.rglob('*_cal.asdf') if p.is_file()})
    if not files:
        raise ValueError('No local *_cal.asdf exposures')
    out = Path(a.out).expanduser().absolute()
    out.mkdir(parents=True)
    (out/'stamps').mkdir()
    with (out/'Candidates.csv').open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    counts = Counter()
    inputs = []
    with (out/'Photometry.csv').open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for i, path in enumerate(files, 1):
            rows = exposure(path, i, targets, a, out)
            if rows:
                inputs.append(str(path))
                writer.writerows(rows)
                counts.update(row['status'] for row in rows)
    report(out/'run.json', dict(options=vars(a), origin=origin, inputs=inputs, counts=dict(counts),
           ids=[k for k, _ in targets], time='exposure start MJD UTC',
           method='Fixed ICRS, native signed exact aperture; not official, difference or total flux',
           aperture_px=AP.radius, sky_px=AP.sky, noise='Independent ERR plus clipped median sky; formal only',
           mask='Any DQ/DQ2, nonfinite SCI/ERR or ERR <= 0; saturation veto inside 8 px',
           psf='Optional fixed 7x7 fit, unit-sum template amplitude only; require PASS and psf_status OK',
           stamp='Background-subtracted nJy/native pixel, bilinear display only; origin lower, N up E left',
           stamp_arcsec_per_pixel=SCALE, stamp_size=2*HALF+1))
    if not inputs:
        raise ValueError('No exposures matched filters')
    from target_report import render
    render(out)
    print('Target:', out, dict(counts))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('coords', nargs='*', metavar='DEG', help='RA DEC in ICRS degrees')
    p.add_argument('--difference', help='Directory containing Rank.csv')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--sources', nargs='+', help='D IDs, e.g. D01 or D00001')
    group.add_argument('--top', type=int, help='First N rows in original Rank.csv order')
    p.add_argument('--local', help='Local L2 directory, recursive *_cal.asdf (unless --plot-only)')
    p.add_argument('--plot-only', metavar='RUN', help='Only draw exposure grids from an existing target run; no L2 reads')
    p.add_argument('--l4', metavar='DIR', help='Add an extra overlay from matching local per-exposure L4 catalogs')
    p.add_argument('--filters', nargs='+', type=str.upper, choices=sorted(coord.FILTERS))
    p.add_argument('--psf', help='Optional shared detector-sampled kernel NPY or DET_SAMP FITS; not total flux')
    p.add_argument('--out', required=True, help='New output directory')
    a=p.parse_args(argv)
    if a.l4 and not Path(a.l4).is_dir():p.error('--l4 needs an existing local catalog directory')
    if a.plot_only:
        if a.coords or a.local or a.difference or a.sources or a.top is not None or a.filters or a.psf:
            p.error('--plot-only uses all original selections; only --l4 and --out are accepted')
        from target_report import plot_grids
        plot_grids(Path(a.plot_only),Path(a.out),a.l4)
        return
    if not a.local:p.error('--local is required for a new measurement run')
    run(a)
    if a.l4:
        from target_report import plot_grids
        plot_grids(Path(a.out),Path(a.out)/'L4',a.l4)


if __name__ == '__main__':
    offline()
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
