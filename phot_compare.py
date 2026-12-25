"""One-to-one, same-exposure matching. Classes are review tags, not detections."""
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, search_around_sky
import astropy.units as u


def pair_indices(left, right, radius):
    if not len(left) or not len(right):
        return {}, {}, {}
    i,j,d,_ = search_around_sky(left,right,radius*u.arcsec)
    edges=sorted(zip(d.arcsec,i,j))
    a,b={},{}
    for dist,x,y in edges:
        a.setdefault(x,[]).append((y,dist))
        b.setdefault(y,[]).append((x,dist))
    def unique(items):
        return len(items)==1 or items[1][1]-items[0][1]>1e-9
    pairs={}
    for x,items in a.items():
        y,dist=items[0]
        if b[y][0][0]==x and unique(items) and unique(b[y]):
            pairs[x]=(y,float(dist))
    return pairs,a,b


def assess(c,o,ambiguous,available,tol):
    if ambiguous or not available:
        return 'E',False,np.nan
    if c is not None and (c['flag']!='OK' or not np.isfinite([c['flux_njy'],c['err_njy']]).all() or c['err_njy']<=0):
        return 'E',False,np.nan
    if o is not None and (any(o[k]!=0 for k in ('psf_flags','warning_flags','image_flags','image_flags2')) or
                          not np.isfinite([o['psf_flux'],o['psf_flux_err']]).all() or o['psf_flux_err']<=0):
        return 'E',False,np.nan
    if o is None:
        return 'C',False,np.nan
    if c is None:
        return 'D',False,np.nan
    if c['flux_njy']<5*c['err_njy'] or o['psf_flux']<5*o['psf_flux_err']:
        return 'E',False,np.nan
    ratio=c['flux_njy']/o['psf_flux']
    return ('B' if abs(ratio-1)>tol else 'A'), True,ratio


def compare(crowd,official,log,opt):
    rows=[]
    for frame in log:
        file=frame['file']
        c=crowd[crowd.file==file]
        o=official[official.file==file]
        pairs,a,b=pair_indices(SkyCoord(c.ra,c.dec,unit='deg'),
                              SkyCoord(o.official_ra.astype(float),o.official_dec.astype(float),unit='deg'),opt.match)
        cr,of=c.to_dict('records'),o.to_dict('records')
        def add(i,j,dist=np.nan):
            x=None if i is None else cr[i]
            y=None if j is None else of[j]
            near_left=len(a.get(i,[]));near_right=len(b.get(j,[]))
            both=x is not None and y is not None
            amb=(max(near_left,near_right)>1 or (not both and near_left+near_right>0))
            label,strict,ratio=assess(x,y,amb,frame['status']!='unavailable',opt.tolerance)
            status='mutual' if both else ('official_only' if x is None else 'crowd_only')
            if frame['status']=='unavailable':status='no_reference'
            rows.append({**(x or {}),**(y or {}),'status':status,'sep_arcsec':dist,'ambiguous':amb,
                         'n_official':near_left,'n_crowd':near_right,'strict':strict,'ratio':ratio,'class_code':label})
        taken=set()
        for i in range(len(cr)):
            j,dist=pairs.get(i,(None,np.nan));add(i,j,dist);taken.add(j)
        for j in range(len(of)):
            if j not in taken:add(None,j)
    cols=list(dict.fromkeys([*crowd.columns,*official.columns,'status','sep_arcsec','ambiguous',
                              'n_official','n_crowd','strict','ratio','class_code']))
    phot=pd.DataFrame(rows,columns=cols)
    if phot.source_id.count()!=len(crowd) or phot.label.count()!=len(official):
        raise ValueError('Non-conserving cross-match')
    center=SkyCoord(opt.ra,opt.dec,unit='deg')
    cat=crowd[['source_id','ra','dec']].drop_duplicates().copy()
    if cat.source_id.duplicated().any():raise ValueError('Unstable source coordinates')
    cat['distance_arcsec']=center.separation(SkyCoord(cat.ra,cat.dec,unit='deg')).arcsec
    groups=phot.groupby('source_id')
    counts=pd.crosstab(phot.source_id,phot.class_code)
    for k in 'ABCE':
        cat['n_'+k]=cat.source_id.map(counts[k]).fillna(0).astype(int) if k in counts else 0
    # B has priority over A. A C tag needs a valid comparison and no mutual pair.
    cat['n_match']=cat.source_id.map(groups.sep_arcsec.count())
    cat['class_code']=np.select([cat.n_B>0,cat.n_A>0,(cat.n_C>0)&(cat.n_match==0)],['B','A','C'],default='E')
    return cat.sort_values('distance_arcsec'),phot

def compare_references(refs,logs,opt,out):
    """Direct L4 vs rerun matches, not inferred via CrowdScope identities."""
    left,right=refs['l4'],refs['official']
    usable=[{r['file'] for r in logs[k] if r['status']!='unavailable'} for k in ('l4','official')]
    rows=[]
    for name in sorted(usable[0]&usable[1]):
        l=left[left.file==name].reset_index(drop=True)
        r=right[right.file==name].reset_index(drop=True)
        sky=lambda t:SkyCoord(t.official_ra,t.official_dec,unit='deg')
        pairs,a,b=pair_indices(sky(l),sky(r),opt.match)
        for i,(j,d) in pairs.items():
            x,y=l.iloc[i],r.iloc[j]
            clean=len(a[i])==len(b[j])==1 and all(
                v.psf_flux_err>0 and v.psf_flux>=5*v.psf_flux_err and np.isfinite(v.psf_flux) and
                all(v[k]==0 for k in ['psf_flags','warning_flags','image_flags','image_flags2']) for v in (x,y))
            rows.append([name,x.band,x.label,y.label,d,x.psf_flux,y.psf_flux,clean,y.psf_flux/x.psf_flux if clean else np.nan])
    pd.DataFrame(rows,columns='file band l4_label rerun_label sep_arcsec l4_njy rerun_njy strict ratio'.split()).to_csv(
        out/'comparison'/'l4_vs_rerun.csv',index=False)
