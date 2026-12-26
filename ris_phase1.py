"""Planning interface for local RomanISim; no exposure during preflight."""
import logging
import time
import warnings
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from astropy.utils import iers
from ris_products import ids, inspect_run, probe, save_ris


def add_parser(subs, fn):
    check = fn.__name__ == 'check'
    desc = ('Preflight without simulating; --run DIR checks saved products read-only.' if check else
            'Simulate one Roman WFI SCA offline; verify after saving. Use a new directory.')
    a = subs.add_parser(fn.__name__, help=desc, description=desc, allow_abbrev=False,
                        epilog=f'Example: python roman.py planning {fn.__name__} 315.89877 45.75153 --mag 22 --band F106 --date 2026-12-17T23:44:41.993 --ma 1009 --sca 5 --seed 108905 --out new_dir')
    a.set_defaults(fn=fn)
    a.add_argument('--cache', type=Path, help='Local CRDS root, default CRDS_PATH')
    a.add_argument('--context', help='Pinned roman_NNNN.pmap; otherwise uses CRDS_CONTEXT')
    if check:
        a.add_argument('--run', type=Path, help='Existing simulation directory; no simulation or writes')
    for name, default in [('ra', 315.89876969225), ('dec', 45.75153283211)]:
        a.add_argument(name, type=float, help='ICRS pointing in degrees', **({'nargs':'?', 'default':default} if check else {}))
    source = a.add_mutually_exclusive_group(required=not check)
    source.add_argument('--mag', type=float, help='AB magnitude of a PSF at the SCA center')
    source.add_argument('--catalog', type=Path, help='Local RomanISim ECSV; ra, dec in degrees')
    a.add_argument('--flux-unit', type=str.lower, choices=['jy','njy','maggies'], help='Catalog band units (default: column unit or maggies)')
    for key, typ, default in [('band',str.upper,'F106'), ('date',str,'2026-12-17T23:44:41.993'),
                              ('ma',int,1009), ('sca',int,5), ('seed',int,108905)]:
        a.add_argument('--'+key, type=typ, required=not check, default=default)
    a.add_argument('--level', type=int, choices=[1,2], default=2, help='L2 by default; L1 save only (HOLD)')
    a.add_argument('--out', type=Path, required=not check, help='New output directory; never reuse products')


def point(ra, dec, band, mag):
    if not np.isfinite(mag):
        raise ValueError('Nonfinite AB magnitude')
    with np.errstate(over='ignore'):
        flux = float(np.power(10., -0.4*mag))
    return Table(dict(source_id=[1], ra=[ra], dec=[dec], type=['PSF'], n=[1.],
                      half_light_radius=[0.], pa=[0.], ba=[1.], **{band:[flux]}),
                 meta={'description':'Synthetic SCA-center PSF', 'AB_mag':mag})


def normalize(cat, band, unit=None):
    cat = cat.copy()
    if 'source_id' not in cat.colnames:
        cat['source_id'] = np.arange(1, len(cat)+1)
    ids(cat)
    if cat['source_id'].dtype.kind not in 'iu' or np.any(cat['source_id'] < 0) or np.any(cat['source_id'] > np.iinfo(np.int64).max):
        raise ValueError('RomanISim requires nonnegative signed-64-compatible integer source IDs')
    for key in ('ra','dec',band):
        c = cat[key]
        if c.ndim != 1 or np.ma.getmaskarray(c).any() or c.dtype.kind not in 'iuf':
            raise ValueError('Invalid or masked '+key)
        values = np.asarray(c, float)
        if key == band:
            inferred = None
            if c.unit is not None:
                if c.unit == u.Jy:
                    inferred = 'jy'
                elif c.unit == u.nJy:
                    inferred = 'njy'
                elif c.unit == u.maggy or str(c.unit).lower() in ('maggy','maggies'):
                    inferred = 'maggies'
                else:
                    raise ValueError('Expected Jy, nJy or maggies')
            if inferred and unit and unit != inferred:
                raise ValueError('Conflicting flux units')
            unit = unit or inferred or 'maggies'
            if unit in ('jy','njy'):
                values = values / (3631. if unit == 'jy' else 3631e9)
            if not (values > 0).all():
                raise ValueError('Expected positive fluxes')
        elif c.unit is not None:
            values = c.quantity.to_value(u.deg)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite '+key)
        cat.replace_column(key, values)
    if not (((cat['ra'] >= 0) & (cat['ra'] < 360) & (abs(cat['dec']) <= 90)).all()):
        raise ValueError('Invalid ICRS degrees in scene')
    cat.meta.update(input_flux_unit=unit, flux_unit='maggies', band=band, coordinate_unit='deg')
    return cat


def prepare(o, directory, report):
    if not (0 <= o.ra < 360 and -90 <= o.dec <= 90 and 1 <= o.sca <= 18 and o.ma > 0 and o.seed > 0):
        raise ValueError('Invalid pointing, SCA, MA table or seed')
    if not re.fullmatch('F[0-9]{3}', o.band):
        raise ValueError('Expected a WFI filter such as F106')
    date = Time(o.date, scale='utc').isot
    if o.catalog:
        report['catalog_sha256'] = hashlib.sha256(o.catalog.read_bytes()).hexdigest()
        cat = normalize(Table.read(o.catalog, format='ascii.ecsv'), o.band, o.flux_unit)
    else:
        if o.flux_unit:
            raise ValueError('--flux-unit applies only to --catalog')
        cat = normalize(point(o.ra, o.dec, o.band, o.mag), o.band)
    probe(directory, report['versions']['romanisim'] or 'engineering')
    report['write_probe'] = 'PASS'
    import galsim
    from romanisim import image, catalog, ris_make_utils as ris
    from romanisim.models import wcs
    ctx = os.getenv('CRDS_CONTEXT','')
    cache = os.getenv('CRDS_PATH')
    if not (cache and re.fullmatch(r'roman_\d+\.pmap',ctx) and (Path(cache)/'mappings/roman'/ctx).is_file()):
        raise ValueError('Need CRDS_PATH with a pinned local Roman pmap: '+ctx)
    if not any(os.getenv(k) and (Path(os.environ[k])/'version.txt').is_file() for k in ('STPSF_PATH','STPSF_DATA')):
        raise ValueError('Need local STPSF data with version.txt')
    import stpsf
    meta = ris.set_metadata(date=date, bandpass=o.band, sca=o.sca, ma_table_number=o.ma, usecrds=True)
    wcs.fill_in_parameters(meta, SkyCoord(o.ra,o.dec,unit='deg'), boresight=False, pa_aper=0.)
    report['read_pattern'] = [list(map(int, row)) for row in meta['exposure']['read_pattern']]
    pattern = report['read_pattern']
    if o.ma == 1009 and (list(map(len, pattern)) != [1,2,4,16,10,4,1] or
                         sum(pattern, []) != list(range(1,39))):
        raise ValueError('Unexpected SCI1009 read pattern; inspect the pinned context')
    report['date_utc'] = date
    if not o.catalog:
        world = wcs.get_wcs(meta,usecrds=True).toWorld(galsim.PositionD(2044.,2044.))
        cat = normalize(point(float(world.ra/galsim.degrees)%360, float(world.dec/galsim.degrees), o.band, o.mag), o.band)
        report['center_deg'] = [float(cat[k][0]) for k in ('ra','dec')]
    path = directory/'scene.ecsv'
    cat.write(path, format='ascii.ecsv')
    report.update(objects=len(cat), input_flux_unit=cat.meta['input_flux_unit'],
                  scene_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    cat = Table.read(path, format='ascii.ecsv')
    if len(catalog.table_to_catalog(cat.copy(), [o.band])) != len(cat):
        raise ValueError('Catalog conversion lost sources')
    kwargs = dict(usecrds=True, psftype='stpsf', level=o.level, persistence=None, rng=galsim.UniformDeviate(o.seed))
    inspect.signature(image.simulate).bind(meta, cat, **kwargs)
    return image.simulate, meta, cat, kwargs


def run(o, preflight=False):
    from roman_detector import offline, packages
    from importlib.metadata import version, PackageNotFoundError
    offline()
    iers.conf.auto_download = False
    if preflight and o.run:
        if o.out or o.mag is not None or o.catalog:
            raise ValueError('Use --run DIR alone')
        saved = json.loads((o.run/'planning.json').read_text())
        if saved.get('scene_sha256') != hashlib.sha256((o.run/'scene.ecsv').read_bytes()).hexdigest():
            raise ValueError('Scene checksum mismatch')
        return inspect_run(o.run, saved['arguments'])
    if o.context:
        os.environ['CRDS_CONTEXT'] = o.context
    if o.cache:
        os.environ['CRDS_PATH'] = str(o.cache.resolve())
    if preflight and not o.catalog and o.mag is None:
        o.mag = 22.
    versions = packages()
    for key in ('romanisim','galsim','gwcs'):
        try:
            versions[key] = version(key)
        except PackageNotFoundError:
            versions[key] = None
    args = {k:str(v) if isinstance(v,Path) else v for k,v in vars(o).items() if k != 'fn'}
    json.dumps(args, allow_nan=False)
    report = dict(status='HOLD', arguments=args, versions=versions, level=o.level, seed=o.seed,
                  meaning='Offline engineering preflight' if preflight else 'RomanISim simulation, not an observation',
                  usecrds=True, offline=True, psftype='stpsf', persistence=None, boresight=False,
                  pa_aper_deg=0., flux_unit='maggies', rng='galsim.UniformDeviate',
                  environment={k:os.getenv(k) for k in ('CRDS_PATH','CRDS_CONTEXT','STPSF_PATH','STPSF_DATA')})
    if o.out:
        o.out.mkdir(parents=True, exist_ok=False)
    class Diagnostics(logging.Handler):
        def emit(self,record):
            if len(messages)<80:
                messages.append(record.name+': '+record.getMessage()[:400])
    messages=[]
    handler=Diagnostics(logging.WARNING)
    logger=logging.getLogger()
    logger.addHandler(handler)
    started=time.monotonic()
    times={}
    stage='prepare'
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('default')
            if not o.out:
                with TemporaryDirectory() as work:
                    prepare(o, Path(work), report)
            else:
                simulate, meta, cat, kwargs = prepare(o, o.out, report)
            times['prepare']=time.monotonic()-started
            if preflight:
                report['status'] = 'PASS'
            else:
                stage='simulate'
                print('Rendering RomanISim scene...',flush=True)
                t0=time.monotonic()
                model, extras = simulate(meta, cat, **kwargs)
                times['simulate']=time.monotonic()-t0
                stage='save'
                t0=time.monotonic()
                save_ris(model, extras, o.out/'simulation.asdf', versions['romanisim'])
                times['save']=time.monotonic()-t0
                stage='readback'
                report['extras'] = sorted(extras)
                if extras.get('simcatobj') is None:
                    raise ValueError('No simcatobj; inspect the saved ASDF')
                Table(extras['simcatobj']).write(o.out/'truth.ecsv', format='ascii.ecsv')
                report.update(inspect_run(o.out, args))
    except Exception as exc:
        report.update(status='HOLD', error=f'{type(exc).__name__}: {exc}')
    finally:
        logger.removeHandler(handler)
        times['total']=time.monotonic()-started
        report['elapsed_seconds']=times
        report['last_stage']=stage
        report['warnings']=messages+[item.category.__name__+': '+str(item.message)[:400] for item in captured[:80]]
        if o.out:
            with (o.out/'planning.json').open('x') as f:
                json.dump(report, f, indent=2, allow_nan=False)
    return report