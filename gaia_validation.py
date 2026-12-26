"""Audit matches to spatially held-out stars, never use fit residuals as validation."""
import json
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from roman_gaia import digest, write, exposure, split


def residuals(reference, detected, radius):
    if not 0 < radius <= 3:
        raise ValueError('Use a radius in (0,3] arcsec')
    if not len(reference) or not len(detected):
        raise ValueError('Need holdout and measured sources')
    ref = SkyCoord(reference['RA'], reference['DEC'], unit='deg')
    sky = SkyCoord(detected['ra'], detected['dec'], unit='deg')
    idx, dist, _ = ref.match_to_catalog_sky(sky)
    back = sky.match_to_catalog_sky(ref)[0]
    use = (back[idx]==np.arange(len(ref))) & (dist.arcsec <= radius)
    # Reject ambiguous candidates on either side.
    if len(sky)>1:
        use &= ref.match_to_catalog_sky(sky, nthneighbor=2)[1].arcsec > radius
    if len(ref)>1:
        use &= sky.match_to_catalog_sky(ref, nthneighbor=2)[1].arcsec[idx] > radius
    i = idx[use]
    dx, dy = ref[use].spherical_offsets_to(sky[i])
    return Table(dict(source_id=reference['source_id'][use], row=detected['row'][i],
                      x=detected['x'][i],y=detected['y'][i], east_mas=dx.mas,
                      north_mas=dy.mas, separation_mas=dist.mas[use]))


def metrics(tab):
    d = np.asarray(tab['separation_mas'])
    if not len(d):
        return dict(matches=0)
    return dict(matches=len(d),median_mas=float(np.median(d)),
                rms_mas=float(np.sqrt(np.mean(d*d))),p95_mas=float(np.percentile(d,95)))


def load(run,radius):
    import roman_datamodels as rdm
    import pyarrow.parquet as pq
    audit = json.loads((run/'audit.json').read_text())
    if audit.get('status')!='RETURNED' or 'gaia' not in audit or audit.get('fixture'):
        raise ValueError('Use a successful full Gaia calibration')
    g = audit['gaia']
    folder = run/'gaia'
    if json.loads((folder/'gaia.json').read_text())!=g:
        raise ValueError('Inconsistent Gaia audit')
    if g['files']['reference']!=audit['reference']['sha256']:
        raise ValueError('Reference changed before fitting')
    cat = run/'local_cat.parquet'
    im = run/'local_cal.asdf'
    for f,expected in [(cat,audit['catalog_sha256']),(im,audit['image_sha256']),
                       (folder/'reference.ecsv',audit['reference']['sha256']),
                       (folder/'holdout.ecsv',g['files']['holdout'])]:
        if digest(f)!=expected:
            raise ValueError('Product changed: '+f.name)
    train, test = [Table.read(folder/(k+'.ecsv')) for k in ('reference','holdout')]
    for t in (train,test):
        if t.meta['snapshot']!=g['snapshot']['sha256'] or t.meta['release']!=g['release']:
            raise ValueError('Invalid snapshot provenance')
    if len(split(train,g['holdout_fraction'])[1]) or len(split(test,g['holdout_fraction'])[0]):
        raise ValueError('Invalid sky split')
    if len(np.intersect1d(train['source_id'],test['source_id'])):
        raise ValueError('Holdout ID leakage')
    cols = pq.read_schema(cat).names
    pair = next(((x,y) for x,y in [('x_psf','y_psf'),('x_centroid','y_centroid'),('x','y')]
                 if x in cols and y in cols),None)
    if not pair:
        raise ValueError('No supported pixel columns')
    x,y = [np.asarray(a.to_numpy(),float) for a in pq.read_table(cat,columns=list(pair)).columns]
    with rdm.open(str(im)) as m:
        if exposure(m)!=g['identity']:
            raise ValueError('Exposure mismatch')
        h,w=m.data.shape
        ok=np.isfinite(x+y)&(x>=0)&(y>=0)&(x<w)&(y<h)
        row=np.flatnonzero(ok)
        ra,dec=m.meta.wcs(x[row],y[row])
        good=np.isfinite(ra)&np.isfinite(dec)
        row=row[good]
        detections=Table(dict(row=row,x=x[row],y=y[row],ra=ra[good],dec=dec[good]))
    # Do not reuse a detection close to a fit reference, even under a different ID.
    if len(detections):
        tr=SkyCoord(train['RA'],train['DEC'],unit='deg')
        sky=SkyCoord(detections['ra'],detections['dec'],unit='deg')
        detections=detections[sky.match_to_catalog_sky(tr)[1].arcsec>radius]
    matched=residuals(test,detections,radius)
    return matched,dict(release=g['release'],snapshot=g['snapshot']['sha256'],
                        identity=g['identity'],holdout=len(test),fit=audit.get('fit'),
                        coordinates=list(pair),**metrics(matched))


def evaluate(run,out,radius=.3,other=None,pair_pixel=.05):
    a,left=load(run,radius)
    report=dict(status='DIAGNOSTIC' if len(a)>=10 else 'HOLD',left=left,radius_arcsec=radius,
                meaning='Against held-out stars in each Gaia release, not external absolute accuracy. Match cut truncates residuals.')
    tables={'left':a}
    if other is not None:
        if not 0 < pair_pixel <= 1 or run.resolve()==other.resolve():
            raise ValueError('Need distinct runs and pair tolerance in (0,1] pixel')
        report['pair_pixel']=pair_pixel
        b,right=load(other,radius)
        if left['identity']!=right['identity'] or left['coordinates']!=right['coordinates']:
            raise ValueError('Different exposures or detection estimators')
        # Pair Roman detections by detector positions, not Gaia source IDs.
        from scipy.spatial import cKDTree
        xy=lambda t:np.column_stack([t['x'],t['y']])
        pairs=cKDTree(xy(a)).query_ball_tree(cKDTree(xy(b)),r=pair_pixel)
        rev=cKDTree(xy(b)).query_ball_tree(cKDTree(xy(a)),r=pair_pixel)
        ii=np.array([k for k,p in enumerate(pairs) if len(p)==1 and len(rev[p[0]])==1],int)
        jj=np.array([pairs[k][0] for k in ii],int)
        report.update(right=right,common_left=metrics(a[ii]),common_right=metrics(b[jj]),
                      status='DIAGNOSTIC' if len(ii)>=10 else 'HOLD')
        tables.update(right=b,common_left=a[ii],common_right=b[jj])
    out.mkdir(parents=True)
    for key,t in tables.items():
        t.write(out/(key+'.ecsv'))
    write(out/'validation.json',report)
    return report