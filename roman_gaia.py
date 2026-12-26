"""Gaia reference preparation and evaluation for individual WFI exposures."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from astropy.utils import iers

from gaia_motion import propagate
from gaia_store import fetch, versions


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def exposure(m):
    return dict(detector=str(m.meta.instrument.detector), band=str(m.meta.instrument.optical_element),
                start=Time(m.meta.exposure.start_time).utc.isot, shape=list(m.data.shape))


def cone(m, margin):
    if m.data.ndim != 2 or not 0 <= margin <= 600:
        raise ValueError('Expected a WFI image and 0..600 arcsec padding')
    h, w = m.data.shape
    u = np.linspace(0, 1, 33)
    z = np.zeros_like(u)
    x = np.r_[u, u, z, z+1] * (w-1)
    y = np.r_[z, z+1, u, u] * (h-1)
    sky = m.meta.wcs
    ra, dec = map(float, sky((w-1)/2, (h-1)/2))
    radius = float(SkyCoord(ra, dec, unit='deg').separation(SkyCoord(*sky(x,y), unit='deg')).deg.max()) + margin/3600
    if not 0 < radius <= 1:
        raise ValueError('Invalid or oversized WFI footprint')
    return ra, dec, radius


def split(table, holdout):
    if not 0 <= holdout <= .5:
        raise ValueError('Holdout must be between 0 and 0.5')
    # Split on the sky, not Gaia IDs (which can change between releases).
    keys = np.column_stack((np.floor(table['RA']*120), np.floor(table['DEC']*120))).astype(int)
    flag = np.array([int.from_bytes(hashlib.sha256(f'{x}:{y}'.encode()).digest()[:4], 'big')
                     < holdout * 2**32 for x,y in keys], dtype=bool)
    return table[~flag], table[flag]


def prepare(image, cache, release, out, *, backend="tap", online=False, refresh=False, pin=None,
            limit=100000, margin=120., holdout=.2, clean=False, max_ruwe=None, parallax=True):
    import roman_datamodels as rdm
    if backend=='s3':
        from gaia_s3 import fetch_s3, positions, require_options
        require_options(release,clean,max_ruwe,parallax)
    elif backend!='tap':
        raise ValueError('Unknown Gaia backend')
    image, out = Path(image).resolve(strict=True), Path(out).absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError('Use a new Gaia output directory')
    if not image.is_file() or not 0 <= holdout <= .5:
        raise ValueError('Expected a local image and holdout in [0,0.5]')
    with rdm.open(str(image)) as m:
        if type(m).__name__ != 'ImageModel' or str(m.meta.exposure.type) != 'WFI_IMAGE':
            raise ValueError('Need a WFI_IMAGE L2 ImageModel')
        footprint = cone(m, margin)
        epoch = Time(m.meta.exposure.start_time)
        opts=dict(online=online,refresh=refresh,limit=limit,pin=pin)
        if backend=='s3':
            raw,snap=fetch_s3(cache,*footprint,**opts)
            pos,stats=positions(raw,epoch)
        else:
            raw,snap=fetch(cache,release,*footprint,**opts)
            pos,stats=propagate(raw,snap['release'],epoch,clean=clean,max_ruwe=max_ruwe,parallax=parallax)
        chosen=snap['release']
        if not len(pos):
            raise ValueError('No eligible astrometric solutions')
        x, y = m.meta.wcs.invert(np.asarray(pos['RA']), np.asarray(pos['DEC']))
        h,w = m.data.shape
        inside = (x>=-.5)&(x<w-.5)&(y>=-.5)&(y<h-.5)
        pos = pos[inside]
        pos.meta.clear()
        pos.meta.update(release=chosen, epoch_utc=epoch.utc.isot, snapshot=snap['sha256'])
        pos['predicted_x'], pos['predicted_y'] = x[inside], y[inside]
        identity = exposure(m)
    # Distinct IDs can share a position. Do not weight such a position twice.
    _, idx, counts = np.unique(np.stack((np.asarray(pos['RA']), np.asarray(pos['DEC'])), axis=1), axis=0,
                                return_inverse=True, return_counts=True)
    unique = pos[counts[idx.ravel()]==1]
    train, test = split(unique, holdout)
    report = dict(backend=backend,image=str(image), identity=identity, requested=release, release=chosen,
                  cone_deg=list(footprint), margin_arcsec=margin, snapshot=snap, propagation=stats,
                  in_frame=len(pos), duplicate_positions=len(pos)-len(unique),
                  holdout_fraction=holdout, candidates=len(train), held_out=len(test),
                  status='READY' if len(train)>=10 else 'HOLD',
                  meaning='Geometric candidates, not matches. Finite padding is not a completeness guarantee.')
    out.mkdir(parents=True)
    files = {}
    for name, data in [('propagated',pos), ('reference',train), ('holdout',test)]:
        path = out/(name+'.ecsv')
        data.write(path, format='ascii.ecsv')
        files[name] = digest(path)
    report['files'] = files
    write(out/'gaia.json',report)
    return report


def fit_info(im):
    values = im.meta.get('wcs_fit_results') or {}
    result = {}
    for key in ('status','nmatches','rmse','mae','rms','fitgeom','shift','rot','scale'):
        if key in values:
            value = np.asarray(values[key]).tolist()
            try:
                json.dumps(value,allow_nan=False)
            except (ValueError,TypeError):
                continue
            result[key] = value
    return result


def check_reference(path):
    path = Path(path).resolve(strict=True)
    tab = Table.read(path)
    if len(set(k.upper() for k in tab.colnames))!=len(tab.colnames):
        raise ValueError('Ambiguous case-insensitive column names')
    cols = {key.upper(): key for key in tab.colnames}
    if not {'RA','DEC'} <= cols.keys():
        if 'SKY_CENTROID' not in cols:
            raise ValueError('Expected RA and DEC or sky_centroid')
        c = tab[cols['SKY_CENTROID']]
        ra,dec = c.ra.deg,c.dec.deg
    else:
        ra,dec = [tab[cols[k]] for k in ('RA','DEC')]
        if any(str(getattr(v,'unit',None)) not in ('None','deg') or np.ma.getmaskarray(v).any() for v in (ra,dec)):
            raise ValueError('Expected unmasked coordinates in degrees')
    if not np.all((ra>=0)&(ra<360)&(dec>=-90)&(dec<=90)):
        raise ValueError('Invalid reference coordinates')
    if len(tab)<10 or len(np.unique(np.stack((np.asarray(ra),np.asarray(dec)),axis=1),axis=0))!=len(tab):
        raise ValueError('Need at least ten distinct stars; remove duplicates')
    return dict(sha256=digest(path), rows=len(tab), epoch_utc=tab.meta.get('epoch_utc'))


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cmds = p.add_subparsers(dest='task',required=True)
    for name in ('versions','query','update','prepare'):
        q = cmds.add_parser(name, allow_abbrev=False,description={
            'versions':'List supported Gaia releases in cache or probe ESA TAP metadata.',
            'query':'Obtain or reuse a cone and prepare exposure references. Offline unless --online.',
            'prepare':'Prepare references from a verified cached cone only.',
            'update':'Refresh this footprint into a new snapshot and prepare references. Requires --online.'}[name])
        q.add_argument('--backend',choices=['tap','s3'],default='tap',help='s3: STCAL GAIADR3_S3; explicitly request dr3')
        q.add_argument('--cache',type=Path,default=Path('references'))
        mode = q.add_mutually_exclusive_group()
        if name!='prepare':
            mode.add_argument('--online',action='store_true',help='Allow network access to the selected backend')
        mode.add_argument('--offline',action='store_true',help='Cache only (default)')
        if name=='versions':
            continue
        q.add_argument('--release',choices=['latest','dr3','dr4'],default='latest')
        q.add_argument('--image',required=True,type=Path,help='Local WFI L2 ASDF')
        q.add_argument('--out',required=True,type=Path,help='New directory')
        q.add_argument('--pin',help='Require a cached SHA-256')
        q.add_argument('--limit',type=int,default=100000)
        q.add_argument('--margin',type=float,default=120.,help='Cone padding in arcsec')
        q.add_argument('--holdout',type=float,default=.2,help='Sky block fraction [0,0.5]')
        q.add_argument('--clean',action='store_true',help='Use release-specific conservative cuts')
        q.add_argument('--max-ruwe',type=float)
        q.add_argument('--no-parallax',dest='parallax',action='store_false')
    for name in ('evaluate','compare'):
        q = cmds.add_parser(name,allow_abbrev=False)
        q.add_argument('--run',type=Path,required=True,help='Full detector output with Gaia provenance')
        if name=='compare':
            q.add_argument('--other',type=Path,required=True)
            q.add_argument('--pair-pixel',type=float,default=.05,help='Detector matching tolerance in pixels')
        q.add_argument('--radius',type=float,default=.3,help='Mutual matching radius in arcsec')
        q.add_argument('--out',type=Path,required=True)
    args = vars(p.parse_args())
    task = args.pop('task')
    args.pop('offline',None)
    if not args.get('online'):
        from roman_detector import offline
        offline()
    iers.conf.auto_download=False
    if task=='versions':
        if args.pop('backend')=='s3':
            if args.get('online'):
                p.error('S3 versions checks local capability only. Omit --online.')
            from gaia_s3 import capability
            print(json.dumps(capability(args['cache']),indent=2,allow_nan=False))
            return 0
        data=versions(**args)
        data['meaning']='Highest compatible supported TAP release online or verified cached release offline; not a release calendar.'
        print(json.dumps(data,indent=2,allow_nan=False))
        return int(args['online'] and not data['latest'])
    if task in ('evaluate','compare'):
        from gaia_validation import evaluate
        data=evaluate(**args)
    else:
        if task=='update' and not args.get('online'):
            p.error('update requires --online')
        data=prepare(**args,refresh=task=='update')
    print(json.dumps(data,indent=2,allow_nan=False))
    return int(data['status']=='HOLD')


if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        sys.exit(f'HOLD: {type(exc).__name__}: {exc}')