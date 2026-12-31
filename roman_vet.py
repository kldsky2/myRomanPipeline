"""Offline full-frame SFFT vetting. Diagnostic flags only, not a detection probability."""
import argparse, json, hashlib, re, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from roman_detector import offline


def screen(p):
    p=p.copy()
    if p.empty or not p.id.is_unique or not p.id.str.fullmatch(r'D[0-9]+').all():raise ValueError('Need unique full-frame D identifiers')
    a,b=p.ab_delta_njy,p.ba_delta_njy
    p['reverse_ratio']=(a+b).abs()/(a.abs()+b.abs()).replace(0,np.nan)
    p['offset_px']=np.hypot(p.ab_x-p.ba_x,p.ab_y-p.ba_y)
    p['pair_flag']=np.select([a.isna()|b.isna(),a*b>=0,p.reverse_ratio>.35],['ONE_SIDED','SAME_SIGN','ASYMMETRIC'],default='OPPOSITE')
    p['bright_frame']=np.where(a.fillna(-b)>0,'B','A')
    p.loc[p.pair_flag=='SAME_SIGN','bright_frame']='?'
    return p


def shape(d):
    y,x=np.indices(d.shape);r=np.hypot(x-d.shape[1]//2,y-d.shape[0]//2)
    core=r<=4;ok=np.isfinite(d);bg=d[(r>=6)&(r<=11)&ok]
    valid=np.mean(ok[core]);res=dict(valid=valid,dipole=np.nan,separation=np.nan)
    if valid<.8 or len(bg)<40:return res
    z=np.where(core&ok,d-np.median(bg),0);noise=1.4826*np.median(abs(bg-np.median(bg)))
    z[np.abs(z)<=3*noise]=0
    pos=np.maximum(z,0);neg=np.maximum(-z,0);a=pos.sum();b=neg.sum()
    if a+b>0:res['dipole']=2*min(a,b)/(a+b)
    if min(a,b)>0:res['separation']=abs(np.sum((x+1j*y)*(pos/a-neg/b)))
    return res


def replay(local,p,meta,diff,out):
    from dia_full import scan,grid
    from roman_dia import prepare,psf
    s=meta['settings'];arg=SimpleNamespace(**s);files=[]
    for name in s['pair']:
        paths=[f for f in local.rglob('*_cal.asdf') if f.name==Path(name).name]
        if len(paths)!=1:raise ValueError('Missing or ambiguous discovery exposure: '+name)
        files.append(paths[0])
    frames=[prepare(f,arg.scale,None) for f in files]
    if any(f[4]!=meta['band'] for f in frames) or not np.allclose([f[6] for f in frames],meta['mjd'],rtol=0,atol=1e-7):raise ValueError('Incorrect discovery pair')
    w,dims=grid(frames,arg.scale);cov=np.zeros(dims,dtype='u1');k=psf(None,arg.fwhm)
    tiles=pd.read_csv(diff/'tiles.csv').set_index('tile');log=[];wanted={};panels={}
    for r in p.itertuples():
        for label in ['ab','ba']:
            tile=getattr(r,label+'_tile')
            if pd.isna(tile):continue
            wanted.setdefault(int(tile),[]).append((r,label))
    (out/'replay').mkdir()
    for i,items in wanted.items():
        t=tiles.loc[i]; peaks={'AB':[],'BA':[]}
        rec=scan(arg,w,frames,k,cov,int(t.x0),int(t.y0),i,peaks)
        for r,label in items:
            x,y=[int(getattr(r,label+'_'+key)) for key in ('x','y')]
            hits=[h for h in peaks[label.upper()] if h['x']==x and h['y']==y]
            row=dict(id=r.id,direction=label,tile=i,status='NOT_REPRODUCED',solver=rec[label.upper()])
            log.append(row)
            if len(hits)!=1:continue
            h=hits[0];row.update(score=h['score'],delta_njy=h['delta_njy'])
            if not all(np.isclose(h[key],getattr(r,label+'_'+key),rtol=1e-3,atol=1e-4) for key in ['score','delta_njy']):continue
            stack=h['stamp'];dx=x-int(r.x);dy=y-int(r.y)
            if max(abs(dx),abs(dy))>1:raise ValueError('Inconsistent discovery centroids')
            ix=2 if label=='ab' else 3
            row.update(status='MATCH',**shape(stack[ix]))
            stack=stack[:,1-dy:26-dy,1-dx:26-dx]
            panels.setdefault(r.id,dict(A=stack[0],B=stack[1]))[label.upper()]=stack[ix]
    for key,v in panels.items():np.savez_compressed(out/'replay'/(key+'.npz'),**v)
    q=pd.DataFrame(log);q.to_csv(out/'Replay.csv',index=False);return q


def summary(sel,native,rep):
    rows=[]
    for r in sel.itertuples():
        flags=[];q=rep[rep.id==r.id];g=native[native.id==r.id];pair=g[g.role.isin(['A','B'])]
        if r.pair_flag!='OPPOSITE':flags.append(r.pair_flag)
        if len(q)!=2 or not q.status.eq('MATCH').all():flags.append('INCOMPLETE_REPLAY')
        if 'dipole' in q and ((q.dipole>.5)&(q.separation>1)).any():flags.append('DIPOLE_LIKE')
        if 'valid' in q and (q.valid<.8).any():flags.append('MASK_NEAR_PEAK')
        if len(pair)!=2 or not pair.diagnostic_snr.notna().all():flags.append('PAIR_INCOMPLETE')
        bright=g[g.role==r.bright_frame];psf='UNRESOLVED'
        if g.quality_unknown_or_bad.any():flags.append('QUALITY_HOLD')
        if 'dipole' in q and (q.dipole>.5).any():flags.append('MIXED_RESIDUAL')
        if len(bright):
            f=bright.iloc[0];psf=str(f.psf_flag)
            if psf!='FITTED':flags.append('NO_PSF_TEST')
            elif f.residual_fraction>.65:flags.append('PSF_RESIDUAL')
            if f.concentration-f.control_concentration>.1:flags.append('SHARP_CORE')
            if f.diagnostic_snr>=5 and len(pair)==2 and not np.isfinite(pair.diagnostic_snr).all():flags.append('NO_PAIR_CONTRAST')
        peaks=g[g.diagnostic_snr.ge(5)]
        if g.diagnostic_snr.notna().sum()<2:flags.append('INSUFFICIENT_DATA')
        if len(peaks)==1:flags.append('SINGLE_FRAME')
        elif len(peaks)>1:flags.append('MULTIPLE_BRIGHT_FRAMES')
        else:flags.append('NO_NATIVE_SUPPORT')
        rows.append(dict(id=r.id,ra=r.ra,dec=r.dec,bright_role=r.bright_frame,psf_flag=psf,
                         reverse_ratio=r.reverse_ratio,diagnostic_peaks=len(peaks),n_checked=g.diagnostic_snr.notna().sum(),
                         max_balance=q.dipole.max() if 'dipole' in q else np.nan,
                         bright_residual=bright.residual_fraction.iloc[0] if len(bright) else np.nan,
                         flags=';'.join(flags),
                         decision='REVIEW_ONLY',atlas_page=r.page))
    return pd.DataFrame(rows)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ['difference','local','out']:ap.add_argument('--'+opt,type=Path,required=True)
    ap.add_argument('--l4',type=Path,help='Optional same-exposure catalogs')
    group=ap.add_mutually_exclusive_group();group.add_argument('--sources',nargs='+');group.add_argument('--top',type=int,default=10)
    a=ap.parse_args(argv);diff=a.difference.resolve();dest=a.out.absolute()
    if dest.exists() or a.top<1:ap.error('Use a new output folder and positive top')
    if a.l4 and not a.l4.is_dir():ap.error('Missing local L4 directory')
    meta=json.loads((diff/'run.json').read_text());path=diff/'Rank.csv'
    if not meta['settings'].get('full_frame') or meta.get('method')!='sfft':ap.error('Expected full-frame SFFT results')
    p=screen(pd.read_csv(path));p.insert(0,'rank',np.arange(1,len(p)+1))
    if len(p)!=meta['selected']:ap.error('Incomplete Rank.csv')
    if a.sources:
        if len(set(a.sources))!=len(a.sources) or set(a.sources)-set(p.id):ap.error('Use distinct IDs from this Rank.csv')
        sel=p.set_index('id',drop=False).loc[a.sources].reset_index(drop=True)
    else:sel=p.head(a.top)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp);p.to_csv(out/'Screen.csv',index=False);sel.to_csv(out/'Selected.csv',index=False)
        rep=replay(a.local,sel,meta,diff,out)
        from vet_native import inspect
        g=inspect(a.local,sel,meta,out)
        if set(g.id)!=set(sel.id) or g.duplicated(['id','file']).any():raise ValueError('Invalid native frame inventory')
        if a.l4:g=matches(a.l4,g,sel)
        g.to_csv(out/'Frames.csv',index=False)
        v=summary(sel,g,rep);v.to_csv(out/'Vetting.csv',index=False)
        info=dict(difference=str(diff),rank_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pair=meta['settings']['pair'],
                  band=meta['band'],mjd=meta['mjd'],discovery_status=meta['status'],screened=len(p),selected=list(sel.id),
                  pair_flags=p.pair_flag.value_counts().to_dict(),replay=rep.status.value_counts().to_dict(),
                  local=str(a.local.resolve()),l4=str(a.l4.resolve()) if a.l4 else None,status='DIAGNOSTIC_ONLY')
        (out/'run.json').write_text(json.dumps(info,indent=2))
        from vet_report import render
        render(out,p,v,g,rep,info)
        out.rename(dest)
    print(dest,info['pair_flags'],info['replay'])


def matches(l4,g,sel):
    from target_l4 import _sources
    from phot_official import lookup
    files=[Path(f) for f in g.file.unique()];cats=lookup(files,l4,optional=True)
    g=g.copy();g['l4_status']='NO_MATCH';g['nearest_arcsec']=np.nan;g['l4_label']=''
    for file in files:
        cat=cats.get(file.name.replace('_cal.asdf','_cat.parquet'))
        if not cat:continue
        ix=g.index[g.file.astype(str)==str(file)]
        try:_,table,sky=_sources(cat,file.name)
        except (ValueError,TypeError,KeyError,OSError):g.loc[ix,'l4_status']='ERROR';continue
        if not len(table):g.loc[ix,'l4_status']='EMPTY';continue
        for i in ix:
            r=sel[sel.id==g.at[i,'id']].iloc[0];sep=SkyCoord(r.ra,r.dec,unit='deg').separation(sky).arcsec;j=np.argmin(sep)
            g.loc[i,['l4_status','nearest_arcsec','l4_label']]=['NEAREST_ONLY',sep[j],str(table.label.iloc[j])]
    g.loc[g.status.isin(['NO_COVERAGE','WCS_ERROR']),['l4_status','nearest_arcsec','l4_label']]=['NO_COVERAGE',np.nan,'']
    return g


if __name__=='__main__':
    offline()
    try:main()
    except (OSError,ValueError) as exc:sys.exit(str(exc))
