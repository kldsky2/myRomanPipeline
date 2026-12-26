"""Explicit GAIADR3_S3 backend. Never use ESA TAP as a fallback."""
from datetime import datetime, timezone
from importlib.metadata import version
import re
import sys

import numpy as np
from astropy.table import Table
from astropy.utils import iers
from gaia_store import _cone, _covers, _entries, _store, REQUIRED

KEY = 'GAIADR3_S3'


def require_options(release, clean, max_ruwe, parallax):
    if release != 'dr3':
        raise ValueError('S3 requires explicit --release dr3 (detector: --gaia-release dr3)')
    if clean or max_ruwe is not None or not parallax:
        raise ValueError('S3 uses native STCAL astrometry; no clean, RUWE or no-parallax override')


def capability(cache):
    from stcal.tweakreg.astrometric_utils import S3_CATALOGS
    from stcal.tweakreg._s3_catalog import _correct_for_proper_motion
    if KEY not in S3_CATALOGS or not callable(_correct_for_proper_motion):
        raise RuntimeError('Installed STCAL lacks the required GAIADR3_S3 interface')
    invalid=[]
    entries=[m for _,m in _entries(cache,KEY,None,invalid)]
    return dict(backend='s3',catalog=KEY,stcal=version('stcal'),supported=True,
                network_tested=False,cached=entries,invalid=invalid)


def validate(table):
    for name in REQUIRED+['parallax']:
        if name not in table.colnames or table[name].dtype.kind not in 'iuf' or table[name].ndim!=1:
            raise ValueError('Missing or invalid S3 field: '+name)
    ids=table['source_id']
    if (not len(table) or ids.dtype.kind not in 'iu' or np.ma.getmaskarray(ids).any()
            or np.any(ids<=0) or len(np.unique(ids))!=len(ids)):
        raise ValueError('Empty Gaia table, ambiguous or non-integer source_id')


def fetch_s3(cache,ra,dec,radius,*,online=False,refresh=False,limit=100000,pin=None):
    coverage=_cone(ra,dec,radius)
    if radius>1 or not 1<=limit<=1000000:
        raise ValueError('S3 radius must be <=1 deg and row limit 1..1000000')
    if pin is not None and not re.fullmatch('[0-9a-f]{64}',pin):
        raise ValueError('Invalid S3 snapshot pin')
    if refresh and (not online or pin is not None):
        raise ValueError('S3 update requires --online without a pin')
    if not refresh:
        invalid=[]
        best=max(((t,m) for t,m in _entries(cache,KEY,pin,invalid)
                  if m['rows']<=limit and _covers(m['coverage'],coverage)),
                 key=lambda item:item[1]['queried_at'],default=None)
        if best is not None:
            return best
        if not online or pin is not None:
            raise FileNotFoundError(f'No verified covering S3 snapshot; invalid={invalid}')
    # Fail before calling get_catalog if this STCAL cannot route to S3.
    from stcal.tweakreg.astrometric_utils import get_catalog, S3_CATALOGS
    from stcal.tweakreg._s3_catalog import _correct_for_proper_motion
    if KEY not in S3_CATALOGS or not callable(_correct_for_proper_motion):
        raise RuntimeError('GAIADR3_S3 not supported; refusing HTTP fallback')
    print('STCAL GAIADR3_S3: querying a sky cone; row cap applies AFTER S3 reads.',flush=True,file=sys.stderr)
    raw=get_catalog(ra,dec,epoch=None,search_radius=radius,catalog=KEY,timeout=600)
    if len(raw)>limit:
        raise ValueError('S3 result exceeds row limit; nothing cached')
    validate(raw)
    raw=raw[REQUIRED+[k for k in raw.colnames if k not in REQUIRED+['epoch','objID','mag']]]
    meta=dict(release='dr3',source=KEY,stcal=version('stcal'),epoch_applied=False,
              coverage=coverage,rows=len(raw),fields=raw.colnames,limit=limit,
              queried_at=datetime.now(timezone.utc).isoformat())
    return _store(cache,KEY,raw,meta)


def positions(raw, epoch):
    # Use the same routine as STCAL get_s3_catalog(epoch=...). Pin the
    # interface in tests; do not apply the TAP motion model a second time.
    from stcal.tweakreg._s3_catalog import _correct_for_proper_motion
    validate(raw)
    t=Table(raw,masked=True,copy=True)
    good=np.ones(len(t),bool)
    for name in ['ra','dec','ref_epoch','pmra','pmdec','parallax']:
        good &= ~np.ma.getmaskarray(t[name]) & np.isfinite(np.asarray(t[name]))
    good &= (t['ra']>=0)&(t['ra']<360)&(abs(t['dec'])<=90)
    if not good.any():
        raise ValueError('No usable S3 astrometry')
    target=float(epoch.decimalyear)
    with iers.conf.set_temp('auto_download',False):
        pos=_correct_for_proper_motion(t[good],target)
    for key in ('ra','dec'):
        if not np.isfinite(pos[key]).all():
            raise ValueError('Nonfinite STCAL coordinates')
        pos.rename_column(key,key.upper())
    pos['target_decimalyear']=target
    return pos,dict(method='STCAL GAIADR3_S3',stcal=version('stcal'),target_decimalyear=target,
                    observer='Earth approximation, not Roman',n_input=len(raw),n_output=len(pos),
                    rejected_invalid=len(raw)-len(pos))