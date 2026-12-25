"""Offline QA of saved CrowdScope products. No fitting or archive access."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from matplotlib.figure import Figure

from phot_named import choose, selection
from phot_rank import ranked, attach
from phot_report import fingerprint, STYLE
from matplotlib import rc_context


def export(fig, dest, stem):
    for suffix in ('.png', '.pdf'):
        fig.savefig(dest / (stem + suffix), dpi=300, bbox_inches='tight', pad_inches=.08)
    fig.clear()


def native(z, title):
    if not {'obs', 'model', 'valid', 'core', 'err', 'psf'} <= set(z.keys()):
        raise ValueError(f'{title}: incomplete cache; need obs/model/valid/core/err/psf (no L2 fallback)')
    data, model, valid, core, err = (z[k] for k in ('obs', 'model', 'valid', 'core', 'err'))
    if (data.ndim != 2 or any(x.shape != data.shape for x in (model, valid, core, err))
            or valid.dtype != bool or core.dtype != bool):
        raise ValueError(f'{title}: invalid image or mask')
    good = valid & core & np.isfinite(data) & np.isfinite(model) & np.isfinite(err) & (err > 0)
    if not good.any():
        raise ValueError(f'{title}: no usable core pixels')
    d, m = (np.where(good, x, np.nan) for x in (data, model))
    r = d - m
    sigma = r / np.where(good, err, np.nan)
    lo, hi = np.percentile(np.concatenate([d[good], m[good]]), [1, 99.8])
    shared = (lo, hi) if hi > lo else (lo - .5, hi + .5)
    fig = Figure(figsize=(12, 4), layout='constrained')
    fig.suptitle(title + ' | valid & core | saturation unknown')
    for i, (ax, image, label) in enumerate(zip(fig.subplots(1, 4), (d, m, r, sigma),
                                               ('Data - background', 'Model', 'Residual', 'Residual / ERR'))):
        lim = np.percentile(abs(image[good]), 99.8) or np.max(abs(image[good])) or 1.
        vmin, vmax = shared if i < 2 else (-lim, lim)
        im = ax.imshow(image, origin='lower', interpolation='nearest', vmin=vmin, vmax=vmax,
                       cmap='viridis' if i < 2 else 'RdBu_r')
        ax.set(title=label, xlabel='Native x [pix]', ylabel='Native y [pix]')
        fig.colorbar(im, ax=ax, orientation='horizontal', label='DN/s' if i < 3 else 'Dimensionless')
    return fig, int(good.sum())


def profile(data, sampling, name, dest, title):
    try:
        from photutils.profiles import RadialProfile, CurveOfGrowth
    except ImportError as exc:
        raise ImportError('QA requires photutils.profiles.RadialProfile and CurveOfGrowth; no fallback') from exc
    if data.ndim != 2 or not np.isfinite(data).all() or min(data.shape) < 5:
        raise ValueError('Expected a finite 2D PSF stamp')
    center = (np.array(data.shape[::-1]) - 1) / 2
    edges = np.arange(int(center.min()) + 1, dtype=float)
    rp = RadialProfile(data, center, edges)
    cg = CurveOfGrowth(data, center, edges[1:])
    total = cg.profile[-1]
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Non-positive outer aperture sum')
    ee = cg.profile / total
    mid, outer = rp.radius / sampling, cg.radius / sampling
    pd.DataFrame(dict(annulus_mid_pix=mid, mean_sample=rp.profile, aperture_pix=outer,
                      aperture_sum=cg.profile, finite_ee=ee)).to_csv(dest / (name + '.csv'), index=False)
    fig = Figure(figsize=(8, 3.6), layout='constrained')
    fig.suptitle(title + '\nFinite stamp only; not an aperture correction', fontsize=10)
    a, b = fig.subplots(1, 2)
    a.plot(mid, rp.profile, '.-')
    b.plot(outer, ee, '.-')
    a.set(xlabel='Annulus midpoint [detector pix]', ylabel='Mean sample [input scale]')
    b.set(xlabel='Aperture radius [detector pix]', ylabel=f'EE relative to {outer[-1]:g} pix')
    export(fig, dest, name)


def comparisons(root, dest, table, shown):
    if 'strict' not in table:
        return 'No cached comparison'
    t = table.copy()
    if not t.strict.isin([True, False]).all():
        raise ValueError('Invalid cached strict flags')
    t['strict'] = t.strict.astype(bool)
    t['branch'] = t.get('reference', 'dual')
    dual = t.branch.eq('dual')
    if dual.any():
        # Crowd-only rows carry no origin. Resolve the actual per-frame method.
        log = root / 'official' / 'availability.csv'
        if 'origin' not in t:
            t['origin'] = None
        origins = t.loc[dual & t.origin.notna(), ['file', 'origin']].drop_duplicates()
        lookup = origins.set_index('file', verify_integrity=True).origin
        if log.is_file():
            lookup = pd.read_csv(log).set_index('file', verify_integrity=True).status.combine_first(lookup)
        t.loc[dual, 'branch'] = t.loc[dual, 'file'].map(lookup).fillna('unknown')
    t.branch = t.branch.replace({'archive': 'l4', 'official': 'rerun'})
    if 'origin' in t and (t.origin.notna() & t.origin.replace({'archive': 'l4'}).ne(t.branch)).any():
        raise ValueError('Conflicting branch provenance')
    counts = t.groupby(['branch', 'band', 'status', 'class_code', 'strict'], dropna=False).size()
    counts.to_csv(dest / 'quality_full.csv', header=['rows'])
    s = t.loc[t.strict].copy()
    if (s.label.isna().any() or not s.class_code.isin(['A', 'B']).all()
            or ('ambiguous' in s and not s.ambiguous.eq(False).all())
            or not s.status.eq('mutual').all() or not s.branch.isin(['l4', 'rerun']).all()
            or s.source_id.isna().any() or s.duplicated(['branch', 'file', 'source_id']).any()
            or s.duplicated(['branch', 'file', 'label']).any()
            or not np.isfinite(s[['ratio', 'psf_flux', 'psf_flux_err', 'flux_njy']].to_numpy(float)).all()
            or not (s.psf_flux_err > 0).all() or not (s.psf_flux > 0).all()
            or not np.allclose(s.ratio, s.flux_njy / s.psf_flux)):
        raise ValueError('Inconsistent cached strict pairs')
    s = s[s.source_id.isin(shown.source_id)].copy()
    s['reference_sn'] = s.psf_flux / s.psf_flux_err
    s.to_csv(dest / 'strict.csv', index=False)
    for branch, g in s.groupby('branch'):
        fig = Figure(figsize=(9, 4), layout='constrained')
        fig.suptitle(f'Strict pairs | CrowdScope / {branch.upper()} | n={len(g)}')
        for ax, col, label in zip(fig.subplots(1, 2), ['psf_flux', 'reference_sn'], ['Flux [nJy]', 'S/N']):
            for band, h in g.groupby('band'):
                ax.scatter(h[col], h.ratio, label=band, s=14, alpha=.7)
            ax.axhline(1, color='0.4', ls='--')
            ax.set(xscale='log', xlabel=branch.upper() + ' ' + label, ylabel='Flux ratio')
            ax.legend(fontsize=8)
        export(fig, dest, branch + '_ratios')
    return {'selected_strict': len(s), 'full_rows': int(counts.sum())}


def mosaic(path, dest, shown, size):
    with fits.open(path, memmap=False) as hdus:
        h = hdus['SCI'] if 'SCI' in hdus else hdus[0]
        w = WCS(h.header, hdus)
        if not w.is_celestial or w.pixel_n_dim != 2 or w.cpdis1 or w.cpdis2 or w.det2im1 or w.det2im2:
            raise ValueError('Expected 2D celestial FITS WCS without lookup distortions')
        unit = h.header.get('BUNIT') or hdus[0].header.get('BUNIT') or 'unit unknown'
        image = h.data
        if not np.issubdtype(image.dtype, np.floating):
            image = image.astype(float)
        for row in shown.itertuples():
            sky = SkyCoord(row.ra, row.dec, unit='deg')
            cut = Cutout2D(image, sky, size, wcs=w, mode='partial', fill_value=np.nan)
            if not np.isfinite(cut.data).any():
                raise ValueError(f'{row.rank_id}: no finite mosaic pixels')
            fig = Figure(figsize=(5, 4), layout='constrained')
            ax = fig.add_subplot(projection=cut.wcs)
            im = ax.imshow(cut.data, origin='lower', interpolation='nearest')
            ax.scatter_coord(sky, facecolors='none', edgecolors='cyan', s=80)
            ax.set_title(row.display)
            ax.coords[0].set_ticks(number=3)
            ax.coords[1].set_ticks(number=4)
            ax.coords[0].set_axislabel('Right ascension')
            ax.coords[1].set_axislabel('Declination')
            fig.colorbar(im, ax=ax, label=str(unit))
            export(fig, dest, row.rank_id + '_sky')
    return str(unit)


@rc_context({**STYLE, "legend.frameon": False, "axes.titlesize": 10})
def run(o):
    root, dest = o.run.resolve(strict=True), o.out.absolute()
    if dest.resolve().is_relative_to(root) or dest.exists() or dest.is_symlink():
        raise ValueError('Use a new output directory outside RUN')
    summary = json.loads((root / 'summary.json').read_text())
    if summary['status'] not in ('COMPLETE', 'PARTIAL') or summary['method'] not in ('dual', 'all', 'crowdscope'):
        raise ValueError('Need a completed or partial CrowdScope cache')
    digest = fingerprint(root)
    if summary.get('science_hash', digest) != digest:
        raise ValueError('Science input fingerprint changed')
    cat = ranked(pd.read_csv(root / 'catalog.csv', float_precision='round_trip'))
    shown = choose(cat, selection(o.sources, None)) if o.sources else cat
    t = attach(pd.read_csv(root / 'photometry.csv'), cat)
    frames = pd.read_csv(root / 'inputs.csv')
    if (frames.empty or not frames.file.map(lambda f: isinstance(f, str) and Path(f).name == f).all()
            or frames.file.map(lambda f: Path(f).stem).duplicated().any()
            or not t.file.map(frames.set_index('file').band).eq(t.band).all()):
        raise ValueError('Invalid exposure keys or bands')
    dest.mkdir(parents=True, exist_ok=False)
    shown.to_csv(dest / 'selected.csv', index=False)
    meta = dict(run=str(root), status=summary['status'], science_hash=digest,
                prior_hash='science_hash' in summary, saturation='unknown', frames=[])
    meta['comparison'] = comparisons(root, dest, t, shown)
    for i, row in enumerate(frames.itertuples(), 1):
        key = f'frame{i:03d}'
        title = f'{row.band} | {row.file}'
        with np.load(root / 'crowdscope' / (Path(row.file).stem + '.npz'), allow_pickle=False) as z:
            fig, n = native(z, title)
            export(fig, dest, key + '_native')
            if z['psf'].shape != (41, 41):
                raise ValueError('Expected CrowdScope 4x PSF (41x41)')
            profile(z['psf'], 4, key + '_psf', dest, f'{key} | {row.band} | empirical')
            meta['frames'].append(dict(key=key, file=row.file, band=row.band, usable=n))
    if o.stpsf:
        with fits.open(o.stpsf, memmap=False) as hdus:
            h = hdus[o.stpsf_ext]
            info = {k: str(h.header.get(k, 'unknown')) for k in ('FILTER', 'DETECTOR', 'PIXELSCL')}
            profile(h.data, 1, 'stpsf', dest, f'STPSF {o.stpsf_ext} {info["FILTER"]}')
            meta['stpsf'] = dict(path=str(o.stpsf.resolve()), extension=o.stpsf_ext, **info)
    if o.mosaic:
        meta['mosaic'] = dict(path=str(o.mosaic.resolve()), size=o.size,
                              unit=mosaic(o.mosaic, dest, shown, o.size))
    if fingerprint(root) != digest:
        raise ValueError('Cache changed during QA')
    (dest / 'qa.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(dest / 'qa.json')


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--run', type=Path, required=True, help='Existing dual/all/crowdscope cache')
    p.add_argument('--out', type=Path, required=True, help='New directory outside RUN')
    p.add_argument('--sources', nargs='+', help='Full-catalog ranks or IDs for ratios and sky cuts (default all)')
    p.add_argument('--mosaic', type=Path, help='Local celestial FITS (SCI or primary)')
    p.add_argument('--size', type=int, default=51, help='Sky cutout side in native pixels')
    p.add_argument('--stpsf', type=Path, help='Existing local STPSF FITS, independent profile only')
    p.add_argument('--stpsf-ext', choices=['DET_SAMP', 'DET_DIST'], default='DET_SAMP')
    o = p.parse_args()
    if not 1 <= o.size <= 4096:
        p.error('Expected --size in [1, 4096]')
    for path in (o.mosaic, o.stpsf):
        if path and not path.is_file():
            p.error(f'Expected local FITS file: {path}')
    run(o)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, ImportError) as exc:
        sys.exit(f'QA failed: {exc}')