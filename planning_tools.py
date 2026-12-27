"""Offline scene construction and paired blank-aperture controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
from astropy import units as u
from astropy.stats import sigma_clipped_stats
from roman_coord import FILTERS

RAD=np.array([5.,10.,14.,15.,20.])


def register(subs):
    a=subs.add_parser('scene',help='Make a rotating square grid around a source center, not a pointing')
    a.add_argument('ra',type=float);a.add_argument('dec',type=float)
    a.add_argument('--band',required=True,choices=sorted(FILTERS))
    a.add_argument('--magnitudes',type=float,nargs='+',required=True)
    a.add_argument('--spacing',type=float,default=45,help='Arcsec')
    a.add_argument('--out',type=Path,required=True);a.set_defaults(fn=scene)
    b=subs.add_parser('blank',help='Signed blank fluxes on an existing RomanISim L2')
    b.add_argument('--input',type=Path,required=True);b.add_argument('--out',type=Path,required=True)
    b.add_argument('--sky',type=float,nargs=2,action='append')
    b.add_argument('--seed',type=int,default=0)
    b.add_argument('--near',type=int,nargs='+',help='Add 20 local controls per isolated source ID')
    b.set_defaults(fn=blank)


def scene(o):
    from ris_phase1 import point
    n=len(o.magnitudes)
    if n>51 or not 0<o.spacing<=3600 or not np.isfinite(o.magnitudes).all():
        raise ValueError('Use at most 51 finite magnitudes and spacing in (0,3600]')
    center=SkyCoord(o.ra,o.dec,unit='deg')
    i,j=np.indices((n,n)).reshape(2,-1)
    pos=center.spherical_offsets_by((i-(n-1)/2)*o.spacing*u.arcsec,(j-(n-1)/2)*o.spacing*u.arcsec)
    mag=np.asarray(o.magnitudes)[(i+j+(n//2+1))%n]
    t=vstack([point(o.ra,o.dec,o.band,0.)]*len(i))
    t['ra']=pos.ra.deg;t['dec']=pos.dec.deg;t['source_id']=np.arange(1,len(i)+1)
    t[o.band]=10.**(-.4*mag)
    if not np.all(np.isfinite(t[o.band]) & (t[o.band]>0)):raise ValueError('Invalid flux')
    t.meta={'flux_unit':'maggies','band':o.band,'coordinate_unit':'deg'}
    t.write(o.out/'scene.ecsv')
    return dict(objects=len(t),meaning='Synthetic input only; verify footprint during simulation')


def measure(m,x,y,K,rings):
    from photutils.profiles import CurveOfGrowth
    i,j=round(x),round(y);sl=np.s_[j-50:j+51,i-50:i+51]
    a=np.array(m.data[sl],float);err=np.array(m.err[sl],float)
    dq=m.dq[sl]!=0;dq2=m.dq2[sl]!=0
    bad=dq|dq2|~np.isfinite(a)|~np.isfinite(err)|(err<=0)
    X=x-i+50;Y=y-j+50;yy,xx=np.indices(a.shape);r=np.hypot(xx-X,yy-Y)
    cg=CurveOfGrowth(np.where(bad,0.,a),(X,Y),RAD,mask=bad,method='exact')
    area=cg.area;raw=cg.profile
    for lo,hi in rings:
        sky=(r>=lo)&(r<hi)&~bad
        bg=sd=np.nan
        if sky.sum()>=100:
            _,bg,sd=sigma_clipped_stats(a[sky],sigma=3,maxiters=5)
        for k,label in enumerate(['5','10','14','15','20','14-15']):
            A=area[k] if k<5 else area[3]-area[2]
            val=raw[k] if k<5 else raw[3]-raw[2]
            full=np.pi*(RAD[k]**2 if k<5 else 29.)
            ok=np.isfinite(bg) and 0<sd<np.inf and A>0 and np.isfinite(val)
            yield dict(sky=f'{lo:g}-{hi:g}',radius=label,sky_n=int(sky.sum()),sky_median=bg,sky_sigma=sd,
                       dq11=int(dq[45:56,45:56].sum()),dq2_11=int(dq2[45:56,45:56].sum()),excluded11=int(bad[45:56,45:56].sum()),
                       coverage=A/full,net_nJy=(val-bg*A)*K if ok else np.nan,valid=int(ok))


def blank(o):
    import pandas as pd
    import roman_datamodels as rdm
    from scipy.spatial import cKDTree
    from ris_products import inspect_run
    rings=o.sky or [(25,40)]
    if any(not 20<lo<hi<=49 for lo,hi in rings) or len(set(map(tuple,rings)))!=len(rings):
        raise ValueError('Use distinct annuli: 20 < inner < outer <= 49')
    meta=json.loads((o.input/'planning.json').read_text())
    if meta.get('last_stage')!='readback' or meta['level']!=2 or meta['status'] not in ('PASS','HOLD'):
        raise ValueError('Need a saved L2 simulation with readback')
    if hashlib.sha256((o.input/'scene.ecsv').read_bytes()).hexdigest()!=meta['scene_sha256']:
        raise ValueError('Scene changed')
    rb=inspect_run(o.input,meta['arguments'])
    if rb['sources']!=meta['sources']:raise ValueError('Readback changed')
    positions={int(r['source_id']):(r['x'],r['y']) for r in rb['sources']}
    tree=cKDTree(list(positions.values()))
    h,w=rb['shape'];local=[]
    for sid in o.near or []:
        for radius,count in [(140,8),(245,12)]:
            for angle in np.arange(count)*2*np.pi/count:
                local.append((str(sid),*(positions[sid]+radius*np.array([np.cos(angle),np.sin(angle)]))))
    rng=np.random.default_rng(o.seed)
    grid=np.stack(np.meshgrid(np.arange(80,w-78,112),np.arange(80,h-78,112)),axis=-1).reshape(-1,2)
    grid=grid+rng.uniform(-5,5,grid.shape)
    if local:
        neighbors=cKDTree([r[1:] for r in local]);grid=grid[neighbors.query(grid)[0]>101]
    grid=grid[tree.query(grid)[0]>120]
    pts=local+[('global',*v) for v in grid]
    coords=np.array([r[1:] for r in pts]);
    if not len(grid) or np.any(coords<51) or np.any(coords>=[w-51,h-51]) or cKDTree(coords).query_pairs(100) or tree.query(coords)[0].min()<120:
        raise ValueError('No valid geometry; select isolated interior controls or omit --near')
    with rdm.open(str(o.input/'simulation.asdf')) as m:
        K=float(m.meta.photometry.conversion_megajanskys)*float(m.meta.photometry.pixel_area)*1e15
        if not 0<K<np.inf or getattr(m,'dq2',None) is None:raise ValueError('Check calibration and DQ2')
        df=pd.DataFrame(dict(point=k,group=g,x=x,y=y,**row) for k,(g,x,y) in enumerate(pts)
                        for row in measure(m,x,y,K,rings))
    df.to_csv(o.out/'measurements.csv',index=False)
    summaries=[]
    for keys,d in df.groupby(['group','sky','radius']):
        for label,sel in [('all_valid',d.valid==1),('core_clear',(d.valid==1)&(d.excluded11==0)&(d.coverage>=.95))]:
            v=d.net_nJy[sel];med=v.median()
            summaries.append(dict(group=keys[0],sky=keys[1],radius=keys[2],selection=label,total=len(d),used=len(v),
                                  median=med,mean=v.mean(),std=v.std(),mad_sigma=1.4826*(v-med).abs().median(),
                                  p05=v.quantile(.05),p95=v.quantile(.95)))
    pd.DataFrame(summaries).to_csv(o.out/'summary_nJy.csv',index=False)
    return dict(status='HOLD' if meta['status']=='HOLD' or not df.valid.any() else 'DIAGNOSTIC',
                prior_status=meta['status'],rows=len(df),positions=len(pts),K=K,scene_sha256=meta['scene_sha256'],
                meaning='Signed blank measurements; shared image. No total uncertainty or PSF-wing correction.')
