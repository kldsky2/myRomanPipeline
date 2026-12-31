"""Offline-first reader for IPAC RAPID Rally products; not a subtraction engine."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    for ext in ('.pdf', '.png'):
        fig.savefig(path.with_suffix(ext), dpi=300, bbox_inches='tight')
    plt.close(fig)


def triptych(images, out, sources=None, origin=1, target_xy=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.9), layout='constrained')
    for ax, (data, unit), title in zip(axes, images, ('Science', 'Reference', 'Difference'), strict=True):
        if data.ndim != 2 or not np.isfinite(data).any():
            raise ValueError(f'No finite 2D image: {title}')
        lo, hi = np.percentile(data[np.isfinite(data)], [0.5, 99.5])
        diff = title == 'Difference'
        if diff:
            hi = max(abs(lo), abs(hi)) or np.nanmax(abs(data)) or 1
            lo = -hi
        im = ax.imshow(np.ma.masked_invalid(data), origin='lower', interpolation='nearest',
                       cmap='RdBu_r' if diff else 'gray', vmin=lo, vmax=hi)
        if sources is not None:
            for positive, color in [(True, 'cyan'), (False, 'red')]:
                sub = sources[sources.isdiffpos == positive]
                ax.scatter(sub.x-origin, sub.y-origin, s=12, facecolors='none', edgecolors=color, lw=.5)
            ax.set(xlim=(-.5, data.shape[1]-.5), ylim=(-.5, data.shape[0]-.5))
        if target_xy is not None:
            ax.plot(*target_xy, marker='+', color='lime', ms=9, mew=.8)
        ax.set(title=title, xlabel='Native x (pixel)')
        ax.tick_params(direction='in', top=True, right=True)
        fig.colorbar(im, ax=ax, orientation='horizontal', label=unit or 'Native value')
    axes[0].set_ylabel('Native y (pixel)')
    save_figure(fig, out / 'images')

FILES = ('diff/bkg_subbed_science_image.fits.gz',
         'diff/awaicgen_output_mosaic_image_resampled_gainmatched.fits.gz',
         'diff/sfftdiffimage_masked.fits.gz', 'xsources.parquet')


def select(a):
    import pandas as pd
    table = pd.read_csv(a.index, dtype=str, keep_default_na=False)
    centers = SkyCoord(table.ra.astype(float), table.dec.astype(float), unit='deg')
    sep = a.target.separation(centers).deg
    use = (sep < a.center_deg) & (table['filter'] == a.band)
    eligible = table[use].copy()
    eligible['center_deg'] = sep[use]
    eligible['row0'] = eligible.index
    eligible['mjdobs'] = eligible.mjdobs.astype(float)
    if not np.isfinite(eligible.mjdobs).all():
        raise ValueError('Invalid mjdobs')
    eligible = eligible.sort_values(['mjdobs', 'center_deg', 'row0'], ascending=[False, True, True])
    if eligible.empty or a.rank > len(eligible):
        raise ValueError('No matching index row at this rank (center selection only)')
    return eligible, eligible.iloc[a.rank-1].to_dict()


def open_product(path):
    if path.startswith('s3://roman-rapid-rally/') and '..' not in path.split('/'):
        import s3fs
        return s3fs.S3FileSystem(anon=True).open(path, 'rb')
    raise ValueError('Expected public s3://roman-rapid-rally/ URI')


def quicklook(a, out, paths):
    import pandas as pd
    import gzip
    from astropy.wcs import WCS
    images = []
    for p in paths[:3]:
        with (open_product(p) if a.remote else open(p, 'rb')) as f:
            with gzip.GzipFile(fileobj=f) as z, fits.open(z, memmap=False) as hdus:
                header = hdus[0].header.copy()
                images.append((hdus[0].data.copy(), hdus[0].header.get('BUNIT', '')))
    if len({d.shape for d, _ in images}) != 1:
        raise ValueError('Mismatched image dimensions')
    with (open_product(paths[3]) if a.remote else open(paths[3], 'rb')) as f:
        cat = pd.read_parquet(f)
    if not cat.isdiffpos.dropna().isin([True, False]).all():
        raise ValueError('Invalid isdiffpos flag')
    cat.to_csv(out/'xsources.csv', index=False)
    w = WCS(header).celestial
    xy = None
    if w.has_celestial:
        x, y = w.world_to_pixel(a.target)
        ny, nx = images[-1][0].shape
        if not (-.5 <= x < nx-.5 and -.5 <= y < ny-.5):
            raise ValueError('Target outside difference frame')
        xy = [float(x), float(y)]
    triptych(images, out, cat, a.origin, xy)
    return dict(target_xy0=xy, catalog_origin=a.origin, sources=len(cat), positive=int(cat.isdiffpos.eq(True).sum()),
                negative=int(cat.isdiffpos.eq(False).sum()), unknown=int(cat.isdiffpos.isna().sum()))


def photometry(alert):
    rows = []
    for kind, group in [('current', [alert['diaSource']]), ('previous', alert.get('prvDiaSources')),
                        ('forced', alert.get('prvDiaForcedSources'))]:
        for d in group or []:
            f, e = (float(d[k]) if d[k] is not None else np.nan for k in ('psfFlux','psfFluxErr'))
            good = np.isfinite(f) and np.isfinite(e) and e > 0
            rows.append(dict(kind=kind, band=d['band'], mjd=float(d['midpointMjd']),
                             psfFlux=f, psfFluxErr=e, usable_error=bool(good),
                             magAB=31.4-2.5*np.log10(f) if np.isfinite(f) and f > 0 else None,
                             magABerr=2.5/np.log(10)*e/f if good and f > 0 else None))
    return sorted(rows, key=lambda x: x['mjd'])


def packet(a, out, paths):
    from rapid_alert_packet import Schema, read_cutout
    import pandas as pd
    import matplotlib.pyplot as plt
    best, distance, count = None, np.inf, 0
    with (open_product(paths[0]) if a.remote else open(paths[0], 'rb')) as fp:
        for item in Schema.retrieve_alerts(fp):
            src = item['diaSource']
            sep = a.target.separation(SkyCoord(src['ra'], src['dec'], unit='deg')).arcsec
            if sep <= a.radius:
                count += 1
                if sep < distance:
                    distance, best = sep, item
    if best is None:
        raise ValueError('No alert within the requested radius; not a flux limit')
    df = pd.DataFrame(photometry(best))
    df.to_csv(out/'lightcurve.csv', index=False)
    bands = sorted(df.band.unique())
    fig, axes = plt.subplots(len(bands), 1, sharex=True, squeeze=False,
                             figsize=(5, 1.6*len(bands)+.7), layout='constrained')
    for ax, band in zip(axes[:,0], bands):
        for forced, fmt, color in [(False, 'o', 'black'), (True, 's', '#285b95')]:
            v = df[(df.band == band) & df.usable_error & ((df.kind == 'forced') == forced)]
            ax.errorbar(v.mjd, v.psfFlux, yerr=v.psfFluxErr, fmt=fmt, color=color,
                        mfc='none' if forced else color, ms=3.8, capsize=1.7, lw=.8,
                        label='Forced' if forced else 'Detection')
        ax.set_ylabel(band+' (nJy)')
        ax.tick_params(direction='in', top=True, right=True)
        ax.ticklabel_format(axis='x', useOffset=False)
    axes[0,0].legend(frameon=False, ncol=2)
    axes[-1,0].set_xlabel('MJD')
    save_figure(fig, out/'lightcurve')
    keys = ['cutoutScience', 'cutoutReference', 'cutoutDifference']
    complete = all(best.get(k) is not None for k in keys)
    if complete:
        triptych([(d,h.get('BUNIT','')) for d,h in map(read_cutout, [best[k] for k in keys])], out)
    metadata = {k: best.get(k) for k in ('schemaVersion','diaSource','diaObject','refStarMatches',
                'refGalaxyMatches','nedMatches','lvsMatches','gaiaMatches','ssMatches')}
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k,x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, bytes):
            return v.hex()
        return None if isinstance(v,float) and not np.isfinite(v) else v
    (out/'metadata.json').write_text(json.dumps(clean(metadata), indent=2, allow_nan=False, default=str))
    return dict(matches=count, separation_arcsec=float(distance), cutouts=complete,
                rows=len(df), source_id=str(best['diaSource']['diaSourceId']),
                object_id=str((best.get('diaObject') or {}).get('diaObjectId','')))


def main():
    p = argparse.ArgumentParser(description='Inspect existing RAPID products, not raw L2 subtraction.',
        epilog='Example: roman.py rapid plan 294.525417 46.209622 --index rally_kepler.csv --band F062')
    p.add_argument('mode', choices=['plan','images','alert'])
    p.add_argument('ra', type=float)
    p.add_argument('dec', type=float)
    p.add_argument('--index', type=Path, help='Local Rally CSV; required for plan and remote access')
    p.add_argument('--band', help='Required with --index, e.g. F062')
    p.add_argument('--center-deg', type=float, default=.05, help='Detector-center preselection only')
    p.add_argument('--rank', type=int, default=1, help='1-based rank, latest eligible exposure first')
    p.add_argument('--origin', type=int, choices=(0,1), default=1, help='Catalog x/y origin for display only')
    p.add_argument('--radius', type=float, default=1., help='Maximum alert separation in arcseconds')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--local', type=Path, help='Local difference directory or single Avro file')
    g.add_argument('--remote', action='store_true', help='Allow anonymous S3 reads; may transfer full products')
    p.add_argument('--out', type=Path, help='New output directory; optional for plan')
    a = p.parse_args()
    if not (0 <= a.ra < 360 and -90 <= a.dec <= 90 and 0 < a.radius <= 648000
            and 0 < a.center_deg <= 180 and a.rank >= 1):
        p.error('Invalid coordinates, radius or rank')
    a.target = SkyCoord(a.ra, a.dec, unit=u.deg)
    if a.mode == 'plan' and (a.remote or a.local):
        p.error('plan uses only a local index')
    if a.mode != 'plan' and (not a.out or not (a.remote or a.local)):
        p.error('Provide --out and either --local or --remote')
    if a.out and a.out.exists():
        p.error('Output already exists')
    info = dict(mode=a.mode, ra=a.ra, dec=a.dec, radius_arcsec=a.radius, remote=a.remote)
    if a.local:
        if a.index or a.band or a.rank != 1:
            p.error('Local products are supplied directly; omit index, band and rank')
        paths = [str(a.local.resolve()/f) for f in FILES] if a.mode == 'images' else [str(a.local.resolve())]
        info['paths'] = paths
    else:
        if not a.index or not a.band:
            p.error('Provide --index and --band')
        eligible, row = select(a)
        images = [row['difference_dir'].rstrip('/')+'/'+f for f in FILES]
        avro = row['packet_dir'].rstrip('/')+'/packets/'+row['packet_file']
        info.update(index=str(a.index.resolve()), center_deg=a.center_deg, rank=a.rank,
                    candidates=len(eligible), selected=row, images=images, packet=avro,
                    warning='Detector center proximity does not guarantee coverage')
        paths = images if a.mode == 'images' else [avro]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
            out = Path(tmp)
            if a.mode == 'plan':
                eligible.to_csv(out/'candidates.csv', index=False)
            else:
                import matplotlib as mpl
                mpl.use('Agg')
                with mpl.rc_context({'font.family':'STIXGeneral','font.size':9,'pdf.fonttype':42,'axes.linewidth':.7}):
                    info.update((quicklook if a.mode == 'images' else packet)(a, out, paths))
            (out/'run.json').write_text(json.dumps(info, indent=2, allow_nan=False))
            out.rename(a.out)
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, ImportError, KeyError, AttributeError) as exc:
        raise SystemExit(f'RAPID: {exc}. See RAPID.md for inputs and optional dependencies.')
