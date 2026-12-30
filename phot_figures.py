"""Offline Roman photometry diagnostics in native, zero-based L2 pixels."""
import csv
from collections import defaultdict
from pathlib import Path

import asdf
import astropy.units as u
from astropy.coordinates import SkyCoord
import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np


LOCAL, OFFICIAL = '#007678', '#ac4122'


def _read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _num(row, key):
    return float(row.get(key) or 'nan')


def _save(fig, path):
    for ext in ('.png', '.pdf'):
        fig.savefig(str(path) + ext, dpi=300, bbox_inches='tight')
    fig.clear()


def _project(wcs, rows, prefix='', registration=None):
    sky = np.array([[_num(r, prefix + k) for k in ('ra', 'dec')] for r in rows]).reshape(-1, 2)
    good = np.isfinite(sky).all(axis=1)
    pixels = np.full_like(sky, np.nan)
    if good.any():
        world=sky[good].T
        if registration is not None:
            center, east, north = registration
            lon,lat=center.spherical_offsets_to(SkyCoord(*world,unit='deg'))
            shifted=center.spherical_offsets_by(lon-east*u.arcsec,lat-north*u.arcsec)
            world=(shifted.ra.deg,shifted.dec.deg)
        pixels[good] = np.array(wcs.invert(*world, with_bounding_box=False)).T
    return pixels


def _scale(data, symmetric=False):
    values = data[np.isfinite(data)]
    if not values.size:
        return -1, 1
    if symmetric:
        a = np.percentile(abs(values), 99.5) or abs(values).max() or 1
        return -a, a
    lo, hi = np.percentile(values, [1, 99.7])
    if lo == hi:
        lo, hi = values.min(), values.max()
    return (lo, hi) if hi > lo else (lo - 1, hi + 1)


def _image(ax, data, extent, limits, residual=False):
    cmap = mpl.colormaps['RdBu_r' if residual else 'gray'].with_extremes(bad='#d2d8df')
    image = ax.imshow(data, origin='lower', extent=extent, interpolation='nearest',
                      cmap=cmap, vmin=limits[0], vmax=limits[1])
    ax.set_autoscale_on(False)
    if not np.isfinite(data).any():
        ax.text(.5, .5, 'No valid pixels', transform=ax.transAxes, ha='center')
    return image


def _stamp(best, band, name, xy, obs, model, x0, y0):
    if not np.isfinite(xy).all():
        return
    x, y = np.floor(xy - [x0, y0] + .5).astype(int)
    h, w = obs.shape
    if not (0 <= x < w and 0 <= y < h):
        return
    region = np.s_[max(y-10, 0):y+11, max(x-10, 0):x+11]
    score = (np.isfinite(obs[y, x]), np.isfinite(obs[region]).sum())
    if not score[1] or (band in best and best[band][0] >= score):
        return
    left, bottom = max(x-10, 0) + x0 - .5, max(y-10, 0) + y0 - .5
    a, b = obs[region].copy(), model[region].copy()
    extent = left, left + a.shape[1], bottom, bottom + a.shape[0]
    best[band] = score, name, a, b, extent, xy.copy()


def _five(folder,stem,sid,xy,obs,model,ref):
    if not np.isfinite(xy).all():return
    x,y=np.rint(xy).astype(int)
    if not (7<=x<obs.shape[1]-7 and 7<=y<obs.shape[0]-7):return
    cut=np.s_[y-7:y+8,x-7:x+8]
    d,a,b=obs[cut],ref[cut],model[cut]
    if not np.isfinite(d).any():return
    fig=Figure(figsize=(10,3.15),layout='constrained')
    axes=fig.subplots(1,5);flux=_scale(np.stack([d,a,b]));res=_scale(np.stack([d-a,d-b]),True)
    for k,(data,title) in enumerate(zip([d,a,d-a,b,d-b],
            ['Observed','L4 + CRDS ePSF','Data - L4 model','CrowdScope','Data - CrowdScope'])):
        ax=axes[k];diff=k in (2,4)
        artist=_image(ax,data,(-7.5,7.5,-7.5,7.5),res if diff else flux,diff)
        ax.scatter(*(xy-[x,y]),s=95,facecolors='none',edgecolors='#00cad8',lw=.8)
        ax.set(title=title,xticks=[],yticks=[])
        if k==0:signal=artist
    fig.colorbar(signal,ax=axes[:2],orientation='horizontal',label='Signal (DN/s)')
    fig.colorbar(artist,ax=axes[3:],orientation='horizontal',label='Residual (DN/s)')
    fig.suptitle(f'{sid}   |   {stem}\nNative pixels; L4 reconstruction, not pipeline residuals. Shared CrowdScope background.')
    _save(fig,folder/f'five_{sid}_{stem}')


def _cached_diagnostic(z, name):
    from phot_crowd import _diagnostic_figure
    valid = np.isfinite(z['valid']) & (z['valid'] != 0)
    return _diagnostic_figure(name, z['obs'], z['model'], valid, z.get('sigma'), 'CrowdScope',
                              sci=z.get('sci'), background=z.get('background'), err=z.get('err'),
                              dq=z.get('dq'), dq2=z.get('dq2'), dq_policy=str(z.get('dq_policy', 'unknown')))


def _exposure(folder, entry, archive, rows, sources, stamps, circle, radius):
    name, band = entry['file'], entry['band']
    with np.load(archive, allow_pickle=False) as z:
        _save(_cached_diagnostic(z, name), folder / ('diagnostic_' + archive.stem))
        original = z.get('sci')
        valid = np.isfinite(z['valid']) & (z['valid'] != 0)
        obs, model = (np.where(valid & np.isfinite(z[k]), z[k], np.nan) for k in ('obs', 'model'))
        x0, y0 = z['x0'].item(), z['y0'].item()
    with asdf.open(entry['path']) as af:
        wcs = af['roman']['meta']['wcs']
        ring = wcs.invert(circle.ra.deg, circle.dec.deg, with_bounding_box=False)
        registration=entry.get('registration')
        local, official = _project(wcs, rows, registration=registration), _project(wcs, rows, 'official_')
        for src, xy in zip(sources, _project(wcs, sources, registration=registration)):
            _stamp(stamps[src['source_id']], band, name, xy, obs, model, x0, y0)

    reference = folder.parent/'official'/archive.name
    if reference.is_file():
        with np.load(reference) as z:
            reconstructed=np.where(valid,z['model'],np.nan)
        for src,xy in zip(sources,_project(wcs, sources, registration=registration)):
            _five(folder,archive.stem,src.get('rank_id','')+'_'+src['source_id'],xy-[x0,y0],obs,model,reconstructed)
    h, w = obs.shape
    extent = x0-.5, x0+w-.5, y0-.5, y0+h-.5
    fig = Figure(figsize=(12, 6), layout='constrained')
    axes = fig.subplots(1, 2)
    display = obs if original is None else original
    limits = _scale(display)
    for ax, title in zip(axes, ('Legacy masked Obs' if original is None else 'Original SCI', 'Catalog positions')):
        image = _image(ax, display, extent, limits)
        ax.set(title=title, xlabel='Native X (pixel)', ylabel='Native Y (pixel)')
    ax.plot(*ring, color='#ffe16b', lw=1, label=f'Search radius: {radius:g} arcsec')
    ax.scatter(*official.T, s=52, marker='o', facecolors='none', edgecolors='#ff885e', label='Official')
    ax.scatter(*local.T, s=42, marker='+', color='#35e6eb', label='CrowdScope')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.16), ncol=3, fontsize=9,
              facecolor='#303740', labelcolor='white', framealpha=1)
    fig.colorbar(image, ax=list(axes), shrink=.75, label=('Background-subtracted rate (DN/s)' if original is None else 'L2 rate (DN/s)'))
    fig.suptitle(f'{band}  |  {name}\nNative L2 orientation (+Y up, +X right); gray-blue = unavailable; see diagnostic for fit mask')
    _save(fig, folder / ('exposure_' + archive.stem))


def _flux(ax, frames, by_file):
    count = 0
    for offset, key, err, color, label, marker in (
            (-.1, 'flux_njy', 'err_njy', LOCAL, 'CrowdScope', 'o'),
            (.1, 'psf_flux', 'psf_flux_err', OFFICIAL, 'Official PSF', 's')):
        for i, name in enumerate(frames, 1):
            row = by_file.get(name, {})
            if key == 'flux_njy' and row.get('flag') != 'OK':
                continue
            value, error = _num(row, key), _num(row, err)
            if not np.isfinite(value):
                continue
            known = np.isfinite(error) and error >= 0
            ax.errorbar(i+offset, value, yerr=error if known else None, fmt=marker,
                        color=color, mfc=color if known else 'white', ms=4, capsize=2)
            count += 1
        ax.plot([], [], marker, color=color, label=label, ms=4)
    n = len(frames)
    ax.set(xlim=(.5, n+.5), xticks=range(1, n+1, max(1, (n+7)//8)),
           xlabel='Exposure index within band (inputs.csv order)', ylabel='Flux (nJy)')
    if count:
        ax.legend(fontsize=8, ncol=2, loc='lower center', bbox_to_anchor=(.5, 1))
    else:
        ax.text(.5, .5, 'No usable photometry', transform=ax.transAxes, ha='center')


def _atlas(folder, rank, src, frames, best, by_file):
    bands = list(frames)
    for start in range(0, len(bands), 4):
        page = bands[start:start+4]
        fig = Figure(figsize=(14, 3.45*len(page)+1.2), layout='constrained')
        fig.suptitle(f"Source {src.get('rank_id','')} / {src['source_id']}  |  ICRS {src['ra']}, {src['dec']} deg  |  "
                     f"Distance {src['distance_arcsec']} arcsec\nNative L2 (+Y up, +X right); cyan ring = catalog position; "
                     'gray-blue = masked. Open flux symbols: no error available. CrowdScope: OK only.')
        for row, band in zip(np.atleast_1d(fig.subfigures(len(page), 1)), page):
            axes = row.subplots(1, 4, width_ratios=[1, 1, 1, 1.7])
            _flux(axes[-1], frames[band], by_file)
            if band not in best:
                row.suptitle(f'{band}  |  No representative frame with valid coverage')
                for ax in axes[:3]:
                    ax.set_axis_off()
                continue
            _, name, obs, model, extent, xy = best[band]
            row.suptitle(f'{band}  |  Exposure {frames[band].index(name)+1}: {name}')
            limits = _scale(obs)
            for ax, data, title, residual in zip(axes, (obs, model, obs-model),
                    ('Observed', 'CrowdScope model', 'Observed - model'), (False, False, True)):
                image = _image(ax, data, extent, _scale(data, True) if residual else limits, residual)
                ax.scatter(*xy, s=95, facecolors='none', edgecolors='#00cad8', lw=1)
                ax.set(title=title, xticks=[], yticks=[])
                row.colorbar(image, ax=ax, orientation='horizontal', label='DN/s', pad=.04, aspect=28)
        _save(fig, folder / f'source_{rank:04d}_page_{start//4+1:02d}')


def _comparison(folder, rows):
    pairs = defaultdict(list)
    for r in rows:
        if r.get('strict', '').strip().lower() not in ('true', '1', 'yes'):
            continue
        point = _num(r, 'psf_flux'), _num(r, 'flux_njy')
        if np.isfinite(point).all():
            pairs[r['band']].append(point)
    fig = Figure(figsize=(7, 7), layout='constrained')
    ax = fig.subplots()
    ax.set(title='Strict pairs by exposure', xlabel='Official PSF flux (nJy)',
           ylabel='CrowdScope PSF flux (nJy)', aspect='equal')
    for band, points in sorted(pairs.items()):
        ax.scatter(*np.array(points).T, s=19, alpha=.7, label=f'{band} (N = {len(points)})')
    if pairs:
        ax.set(xscale='log',yscale='log')
        bounds = (*ax.get_xlim(), *ax.get_ylim())
        ends = min(bounds), max(bounds)
        ax.plot(ends, ends, '--', color='.4', lw=1, zorder=0, label='1:1')
        ax.set(xlim=ends, ylim=ends)
        ax.legend(frameon=False)
    else:
        ax.text(.5, .5, 'No strict pairs with finite fluxes', ha='center', transform=ax.transAxes)
        ax.set(xticks=[], yticks=[])
    _save(fig, folder / 'strict_psf')


def render(out, ra, dec, radius, limit=20):
    """Plot all exposures and strict pairs; atlas of nearest limit sources.

    ICRS coordinates in degrees, search radius in arcsec, both fluxes in nJy.
    Prefer valid central pixels, then most valid stamp pixels, then input order.
    """
    folder = out / 'figures'
    inputs = _read(out / 'inputs.csv')
    center=SkyCoord(ra,dec,unit='deg')
    shifts={r['file']:(center,float(r['east_arcsec']),float(r['north_arcsec']))
            for r in _read(out/'crowdscope'/'crowd_frames.csv')}
    for entry in inputs:
        entry['registration']=shifts[entry['file']]
    archives = [out / 'crowdscope' / (Path(e['file']).stem + '.npz') for e in inputs]
    for path in archives:
        if not path.is_file():
            raise FileNotFoundError(f'Missing CrowdScope exposure archive: {path}')
    rows = _read(out / 'photometry.csv')
    sources = _read(out / 'catalog.csv')[:max(0, limit)]
    frames, exposures = defaultdict(list), defaultdict(list)
    measurements, stamps = defaultdict(dict), defaultdict(dict)
    for r in rows:
        exposures[r['file']].append(r)
        if r['source_id']:
            measurements[r['source_id']][r['file']] = r
    circle = SkyCoord(ra, dec, unit='deg').directional_offset_by(
        np.linspace(0, 360, 361)*u.deg, radius*u.arcsec)
    with mpl.rc_context({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
                         'axes.grid': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'savefig.facecolor': 'white', 'savefig.transparent': False}):
        for e, path in zip(inputs, archives):
            frames[e['band']].append(e['file'])
            _exposure(folder, e, path, exposures[e['file']], sources, stamps, circle, radius)
        for rank, src in enumerate(sources, 1):
            sid = src['source_id']
            _atlas(folder, rank, src, frames, stamps[sid], measurements[sid])
        _comparison(folder, rows)
