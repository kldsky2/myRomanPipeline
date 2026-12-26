"""Offline rendering of completed WFI mosaics, independent of calibration inputs."""
from collections import Counter
import json
from pathlib import Path
import re
import tempfile
import zipfile

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

import roman_coord as coord


def _manifest(rows, stage, level):
    names = {}
    if not isinstance(rows, list):
        raise ValueError(f'Invalid L{level} manifest')
    for row in rows:
        if not isinstance(row, list) or not row or not isinstance(row[0], str):
            raise ValueError(f'Invalid L{level} entry')
        name = Path(row[0]).name  # Never resolve or stat an exposure.
        band = stage.band_of(name, level)
        if name in names or band not in coord.FILTERS:
            raise ValueError(f'Duplicate or unsupported L{level} input: {name}')
        names[name] = band
    return names


def _read(path, band, sky, scale, grid, ninput=None):
    extensions = ['WEIGHT', 'NEXP'] if ninput else ['NORMDIFF', 'COMMON']
    with fits.open(path, mode='readonly', memmap=False) as hd:
        hd.verify('exception')
        if [h.name for h in hd] != ['PRIMARY', *extensions]:
            raise ValueError(f'{path.name}: expected primary and {extensions}')
        for hdu in hd:
            key = f'{path.name}[{hdu.name}]'
            # Verify before Astropy applies unsigned integer scaling to NEXP.
            if hdu.verify_checksum() != 1 or hdu.verify_datasum() != 1:
                raise ValueError(f'{key}: FITS checksum failure')
            h = hdu.header
            if h.get('FILTER') != band or len(hdu.shape) != 2:
                raise ValueError(f'{key}: wrong FILTER or image dimensions')
            if ninput and (h.get('NINPUT') != ninput or h.get('PIXSCALE') != scale):
                raise ValueError(f'{key}: NINPUT or PIXSCALE mismatch')
            w = WCS(h, fix=False)
            xy = w.wcs.crpix - 1
            if (list(w.wcs.ctype) != ['RA---TAN', 'DEC--TAN'] or w.has_distortion
                    or w.wcs.radesys != 'ICRS' or w.wcs.lonpole != 180
                    or not np.allclose(w.wcs.crval, sky, atol=1e-10, rtol=0)
                    or not np.allclose(w.pixel_scale_matrix * 3600, np.diag([-scale, scale]),
                                       atol=1e-10, rtol=0)
                    or not np.array_equal(xy, np.rint(xy))
                    or not np.all((xy >= 0) & (xy < hdu.shape[::-1]))):
                raise ValueError(f'{key}: invalid target, scale or TAN WCS')
            current = (hdu.shape, tuple(map(int, xy)))
            if grid is not None and grid != current:
                raise ValueError(f'{key}: inconsistent WCS grid')
            grid = current
        if ninput and hd[0].header.get('BUNIT') != 'MJy/sr':
            raise ValueError(f'{band}: expected MJy/sr')
        return grid, w, tuple(h.data for h in hd)


def _comparisons(root, dest, stage, sky, scale, grid, label, bands, refs):
    stems = {p.name.removesuffix(s) for s in ('_compare.fits', '_metrics.json')
             for p in root.glob('*' + s)}
    for b, count in Counter(refs.values()).items():
        stems.update([b] if count == 1 else [f'{b}_{i:03d}' for i in range(1, count + 1)])
    done, skipped, used = {}, {}, set()
    for stem in sorted(stems):
        b = stem.split('_')[0]
        if b not in bands or not re.fullmatch(b + r'(?:_\d+)?', stem):
            continue
        cache = root / (stem + '_compare.fits')
        metrics = root / (stem + '_metrics.json')
        missing = [p.name for p in (cache, metrics) if not p.is_file()]
        if missing:
            skipped[stem] = 'Missing L3 cache: ' + ', '.join(missing)
            continue
        rec = json.loads(metrics.read_text(encoding='utf8'))
        name = rec.get('name')
        if rec.get('band') != b or name in used or (refs and refs.get(name) != b):
            raise ValueError(f'{stem}: inconsistent L3 metrics identity')
        _, tan, (ref, diff, common) = _read(cache, b, sky, scale, grid)
        data = fits.getdata(root / (b + '.fits'), memmap=False)
        valid = np.isfinite(data) & np.isfinite(ref)
        if (not np.array_equal(common, valid) or not np.array_equal(np.isfinite(diff), valid)
                or rec.get('common_pixels') != int(valid.sum())):
            raise ValueError(f'{stem}: inconsistent L3 common coverage')
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            work = Path(tmp)
            stage.compare(b, data, ref, work, tan, scale, rec.copy(), stem, label)
            for suffix in ('.png', '.pdf'):
                plot = stem + '_compare' + suffix
                (work / plot).rename(dest / plot)
        done[stem] = b
        used.add(name)
        del data, ref, diff, common, valid
    for b in bands.keys() - set(done.values()):
        skipped.setdefault(b, 'No complete cached L3 comparison')
    return done, skipped


def plot_only(out, ra, dec, stage, rgb=None, rgb_mode='auto'):
    """Return a fresh plot directory; never resume or modify a calibration run."""
    root = Path(out).resolve(strict=True)
    cfg = json.loads((root / 'config.json').read_text(encoding='utf8'))
    sky = coord.validate(ra, dec)
    if sky != (cfg.get('ra'), cfg.get('dec')):
        raise ValueError('Coordinate mismatch with config.json')
    scale = cfg.get('scale')
    if not isinstance(scale, (int, float)) or not .18 <= scale <= .5:
        raise ValueError('Invalid mosaic scale in config.json')
    bands = Counter(_manifest(cfg.get('files'), stage, 2).values())
    refs = _manifest(cfg.get('l3_files', []), stage, 3)
    if not bands or set(refs.values()) - bands.keys():
        raise ValueError('Missing or inconsistent mosaic bands in config.json')
    stage.recipes(bands, rgb, rgb_mode)
    missing = [b + '.fits' for b in sorted(bands) if not (root / (b + '.fits')).is_file()]
    if missing:
        raise ValueError('Missing completed band FITS: ' + ', '.join(missing))
    maps, weights, counts, stats = {}, {}, {}, {}
    grid = None
    for b in sorted(bands):
        grid, _, (d, w, n) = _read(root / (b + '.fits'), b, sky, scale, grid, bands[b])
        target = grid[1]
        valid = np.isfinite(d)
        if (n.dtype.kind not in 'iu' or n.min() < 0 or n.max() > bands[b]
                or not np.isfinite(w).all() or w.min() < 0 or not valid.any()
                or np.isinf(d).any() or not np.array_equal(n > 0, w > 0)
                or not np.array_equal(valid, n > 0)):
            raise ValueError(f'{b}: invalid science, WEIGHT or NEXP coverage')
        bg = float(np.nanmedian(d))
        maps[b], weights[b], counts[b] = d - bg, w, n
        stats[b] = dict(ninput=bands[b], valid=int(valid.sum()), display_bg=bg,
                        overlap=int((n >= 2).sum()), target_nexp=int(n[target[::-1]]))
        del d, w, n, valid

    import matplotlib
    matplotlib.use('Agg')
    label = coord.label(*sky)
    dest = Path(tempfile.mkdtemp(prefix='plots_', dir=root))
    stage.render_maps(maps, dest, scale, target, label, rgb, rgb_mode)
    stage.plates1(maps, weights, counts, dest, scale, target, label)
    del maps, weights, counts
    done, skipped = _comparisons(root, dest, stage, sky, scale, grid, label, bands, refs)
    report = dict(ra=sky[0], dec=sky[1], scale=scale, shape=grid[0], target_xy_zero_based=target,
                  rgb_config=json.loads((dest/'rgb_config.json').read_text()),
                  bands=sorted(bands), stats=stats, rgb=len(bands) >= 3, comparisons=done,
                  skipped_l3=skipped, plots=sorted(p.name for p in dest.iterdir()
                                                  if p.suffix in ('.png', '.pdf')))
    (dest / 'plot_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n',
                                           encoding='utf8')
    with zipfile.ZipFile(dest / 'plots.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(dest.iterdir()):
            if path.suffix in ('.png', '.pdf', '.json'):
                archive.write(path, path.name)
    for stem, reason in skipped.items():
        print(f'Skipping L3 {stem}: {reason}')
    print('Plots:', dest)
    return dest