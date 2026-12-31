"""Common native-field WFI atlases. No fits, downloads or catalog imputation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import asdf
import roman_datamodels  # Register Roman ASDF extensions
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
import astropy.units as u
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib as mpl
from phot_compare import pair_indices, assess
from phot_report import STYLE

LABEL={'l4':'Archive L4','official':'RomanCal','crowdscope':'CrowdScope'}
FLAGS=['psf_flags','warning_flags','image_flags','image_flags2']
BLUE='#1672ba'; RED='#c3541c'


def sky(df):
    return SkyCoord(df.ra.to_numpy(float),df.dec.to_numpy(float),unit='deg')


def group(df, center, match, method):
    """Complete linkage, never two detections from one exposure in a group."""
    df=df.rename(columns={'official_ra':'ra','official_dec':'dec'}).reset_index(drop=True).copy()
    if method=='crowdscope' and 'distance_arcsec' in df:df=df.sort_values('source_id').reset_index(drop=True)
    names=df.file.to_numpy(); pos=sky(df); xyz=pos.cartesian.xyz.value.T
    if method=='crowdscope':
        groups=[list(v) for v in df.groupby('source_id',sort=True).indices.values()]
        rivals=[]
    else:
        # Sparse neighbour pairs, then complete linkage within each component.
        edges=cKDTree(xyz).query_pairs(2*np.sin(np.deg2rad(match/3600)/2))
        owner=np.arange(len(df)); sets={i:{i} for i in owner};cost={}
        for i,j in edges:
            if names[i]!=names[j]:cost[i,j]=np.linalg.norm(xyz[i]-xyz[j])
        from heapq import heapify, heappush, heappop
        heap=[(v,i,j) for (i,j),v in cost.items()];heapify(heap)
        neighbors=[set() for _ in names]
        for i,j in cost:neighbors[i].add(j);neighbors[j].add(i)
        while heap:
            dist,i,j=heappop(heap)
            if cost.get((i,j))!=dist:continue
            sets[i].update(sets.pop(j));owner[list(sets[i])]=i
            del cost[i,j];neighbors[i].remove(j);neighbors[j].remove(i)
            for k in neighbors[i]|neighbors[j]:
                left=tuple(sorted((i,k)));right=tuple(sorted((j,k)))
                v=max(cost.pop(left,np.inf),cost.pop(right,np.inf))
                neighbors[k].discard(j)
                if np.isfinite(v):
                    cost[left]=v;heappush(heap,(v,*left))
                else:
                    neighbors[k].discard(i);neighbors[i].discard(k)
            neighbors[j].clear()
        rivals={k for i,j in edges if names[i]!=names[j] and owner[i]!=owner[j] for k in (i,j)}
        groups=[sorted(v) for v in sets.values()]
    rows=[]
    for inds in groups:
        m=xyz[inds].mean(0);p=SkyCoord(*m,representation_type='cartesian',frame='icrs').spherical
        coord=SkyCoord(p.lon,p.lat);r=df.iloc[inds[0]]
        if method=='crowdscope':coord=pos[inds[0]]
        rows.append(dict(ra=coord.ra.deg,dec=coord.dec.deg,distance_arcsec=center.separation(coord).arcsec,
                         source_id=r.get('source_id',''),ambiguous=any(k in rivals for k in inds),members=inds))
    rows.sort(key=lambda r:(r['distance_arcsec'],r['source_id']))
    ids=np.empty(len(df),object)
    for i,r in enumerate(rows,1):
        inds=r.pop('members');r['rank']=dict(official='R',crowdscope='S',l4='O')[method]+f'{i:04d}'
        ids[inds]=r['rank'];r['rows']=len(inds)
    if method=='crowdscope' and 'rank_id' in df and not np.array_equal(ids,df.rank_id.to_numpy()):
        raise ValueError('Cached rank mismatch')
    df['rank']=ids
    return pd.DataFrame(rows,columns=['rank','source_id','ra','dec','distance_arcsec','ambiguous','rows']),df


def compare_frames(primary, ref, log, opt):
    """Only same-parent, unique, good-quality mutual pairs get flux ratios."""
    rows=[]
    if len(log)!=len({r['file'] for r in log}) or not (set(primary.file)|set(ref.file))<={r['file'] for r in log}:
        raise ValueError('Exposure mismatch in L4 comparison')
    for record in log:
        name=record['file'];l=primary[primary.file==name];r=ref[ref.file==name]
        ok=record['status']=='archive'
        disabled='residual_quality' in l and l.residual_quality.isin(['POOR','SEVERE']).any()
        pairs,a,b=pair_indices(sky(l),sky(r),opt.match)
        ll=l.to_dict('records');rr=r.to_dict('records')
        for i,j in [(i,pairs.get(i,(None,))[0]) for i in range(len(l))]+[(None,j) for j in sorted(set(range(len(r)))-{v[0] for v in pairs.values()})]:
            x=ll[i] if i is not None else {}; y=rr[j] if j is not None else {}
            both=bool(x and y); amb=max(len(a.get(i,[])),len(b.get(j,[])))>1 or (not both and bool(a.get(i) or b.get(j)))
            status='matched' if both else ('primary_only' if x else 'l4_only')
            if not ok:status='no_reference'
            elif amb:status='ambiguous'
            ratio=np.nan;strict=False
            if disabled:status='diagnostic_only'
            if both and ok and not amb and not disabled:
                c=x if opt.method=='crowdscope' else dict(flag='OK' if all(x[k]==0 for k in FLAGS) else 'BAD',flux_njy=x['psf_flux'],err_njy=x['psf_flux_err'])
                _,strict,ratio=assess(c,y,False,True,opt.tolerance)
            rows.append(dict(file=name,band=record['band'],rank=x.get('rank',''),l4_rank=y.get('rank',''),
                 primary_id=x.get('source_id',x.get('label','')),l4_label=y.get('label',''),status=status,
                 sep_arcsec=pairs[i][1] if both else np.nan,strict=strict,ratio=ratio,
                 residual_quality=x.get('residual_quality',''),primary_flag=x.get('flag',''),
                 primary_njy=x.get('flux_njy',x.get('psf_flux')),l4_njy=y.get('psf_flux')))
    return pd.DataFrame(rows,columns='file band rank l4_rank primary_id l4_label status sep_arcsec strict ratio residual_quality primary_flag primary_njy l4_njy'.split())


def field(paths,center,radius,coadd):
    # Resample for display only, on an east-left sky-offset grid.
    step=max(.025,(radius+1)/650);n=int(np.ceil((radius+1)/step));axis=np.arange(-n,n+1)*step
    y,x=np.meshgrid(axis,axis,indexing='ij'); coords=center.spherical_offsets_by(-x*u.arcsec,y*u.arcsec)
    sums={}; coverage=[]
    for path in sorted(map(Path,paths)):
        if not path.is_file():continue
        with asdf.open(path,lazy_load=True) as af:
            dm=af['roman'];m=dm['meta'];band=str(m['instrument']['optical_element']);w=m['wcs']
            if m['filename']!=path.name:raise ValueError('Image identity mismatch: '+path.name)
            sx,sy=w.invert(coords.ra.deg,coords.dec.deg,with_bounding_box=False)
            if not np.isfinite([sx[n,n],sy[n,n]]).all():continue
            h,b=dm['data'].shape; ix,iy=round(sx[n,n]),round(sy[n,n])
            if not (0<=ix<b and 0<=iy<h):continue
            x0=max(0,int(np.nanmin(sx))-2);y0=max(0,int(np.nanmin(sy))-2)
            sl=np.s_[y0:int(np.nanmax(sy))+3,x0:int(np.nanmax(sx))+3];z=np.array(dm['data'][sl],float)
            if coadd:
                weight=np.array(dm['weight'][sl],float)
            else:
                err=np.asarray(dm['err'][sl]);good=(np.asarray(dm['dq'][sl])==0)&np.isfinite(err)&(err>0)
                if dm.get('dq2') is not None:good &= dm['dq2'][sl]==0
                weight=good.astype(float)
                if m['cal_step'].get('flux')!='COMPLETE':
                    factor=float(m['photometry']['conversion_megajanskys'])
                    if not np.isfinite(factor) or factor<=0:raise ValueError('Invalid conversion')
                    z*=factor
            valid=np.isfinite(z)&np.isfinite(weight)&(weight>0);hit=bool(valid[iy-y0,ix-x0]);coverage.append(dict(file=path.name,band=band,center_valid=hit))
            if coadd and not hit:continue
            uv=[sy-y0,sx-x0]
            def sample(a):return map_coordinates(np.where(valid,a,0.),uv,order=1,cval=0.)
            if band not in sums:sums[band]=[np.zeros_like(x),np.zeros_like(x)]
            mask=map_coordinates(valid,uv,order=0,cval=False)
            sums[band][0]+=np.where(mask,sample(z*weight),0.);sums[band][1]+=np.where(mask,sample(weight),0.)
    images={};stretch=[]
    for band,(a,b) in sorted(sums.items()):
        z=np.divide(a,b,out=np.full_like(a,np.nan),where=b>0);v=z[(x*x+y*y<=radius**2)&np.isfinite(z)]
        lo,hi=np.percentile(v,[1,99.8]) if v.size else (0.,1.)
        images[band]=np.arcsinh(10*np.clip((z-lo)/max(hi-lo,1e-12),0,1))/np.arcsinh(10)
        stretch.append(dict(band=band,p01=lo,p998=hi))
    return images,axis,coverage,stretch


def offsets(center,t):
    e,n=center.spherical_offsets_to(sky(t))
    return -e.arcsec,n.arcsec


def images_pdf(dest,title,cat,members,center,images,axis,limit,pairs=None,reference=None):
    bands=sorted(images);rgb=['F213','F158','F106']
    if not set(rgb)<=set(bands):rgb=[bands[-1],bands[len(bands)//2],bands[0]] if len(bands)>=3 else []
    paired=pairs is not None;stem='Compare_8' if paired else 'Ranked_8'
    width=1.32; per=4 if paired else 8;shown=cat.head(limit);N=len(shown)
    if not N:return
    skycolors=['#34e7ff','#ff987c'];ink='#172837';bg='#334455'
    loc=np.linspace(-width/2,width/2,65,endpoint=False)+width/130
    dy,dx=np.meshgrid(loc,loc,indexing='ij');step=axis[1]-axis[0]
    east,north=offsets(center,shown);recipes=' / '.join(rgb) if rgb else 'not available'
    maps=([members,reference] if paired else [members]);offset=[offsets(center,t) for t in maps]
    with PdfPages(dest/(stem+'.pdf')) as pdf:
        for start in range(0,N,per):
            fig=Figure(figsize=(13,12));fig.text(.025,.969,title+('   vs   Archive L4' if paired else ''),fontsize=16,color=ink,weight='bold')
            fig.text(.97,.969,f'{1+start//per} / {(N+per-1)//per}',ha='right')
            fig.text(.025,.945,'North up, east left    |    1.32 arcsec    |    White ticks: primary center    |    Yellow +: target    |    RGB: '+recipes+'    |    Neighbors retained',fontsize=10)
            w=.846/(len(bands)+2);side=min(.096,w-.004)
            for k,b in enumerate(bands+['RGB','Rows']):fig.text(.136+(k+.5)*w,.918,b,ha='center',weight='bold',fontsize=11)
            fig.text(.025,.918,'Rank / offset',weight='bold',fontsize=11)
            for j in range(start,min(N,start+per)):
                row=shown.iloc[j];u0,v0=east[j],north[j];grid=[(dy+v0-axis[0])/step,(dx+u0-axis[0])/step]
                cuts={k:map_coordinates(z,grid,order=1,cval=np.nan) for k,z in images.items()}
                if rgb:
                    color=np.stack([cuts[k] for k in rgb],axis=-1);color[~np.isfinite(color).all(axis=-1)]=[.2,.27,.33]
                for layer,t in enumerate(maps):
                    y=.907-((j-start)*len(maps)+layer)*.106-.101
                    same=members[members['rank']==row['rank']]
                    label=row['rank']+' '+str(row['source_id']) if not layer else 'Archive L4'
                    count=same
                    if layer:
                        pp=pairs[pairs['rank']==row['rank']];keys=pp.loc[pp.status=='matched','l4_rank'].unique();count=pp[pp.status=='matched']
                    fig.text(.025,y+.078,label,weight='bold',fontsize=10,color=ink if not layer else RED)
                    fig.text(.025,y+.057,('%.4f arcsec'%row.distance_arcsec) if not layer else (' / '.join(keys[:2]) or 'No unique match'),fontsize=9)
                    fig.text(.025,y+.036,('%d entries'%len(count)) if not layer else ('%d strict pairs'%int(pp.strict.sum())),fontsize=9)
                    if layer:
                        note='Ambiguous' if (pp.status=='ambiguous').any() else ('L4 incomplete' if (pp.status=='no_reference').any() else '')
                    else:note='Ambiguous' if row.ambiguous else ''
                    fig.text(.025,y+.014,note,color=RED)
                    x1,x2=offset[layer];near=(abs(x1-u0)<.66)&(abs(x2-v0)<.66)
                    for k,b in enumerate(bands+['RGB','Rows']):
                        ax=fig.add_axes([.136+k*w+(w-side)/2,y,side,side*13/12]);ax.set_axis_off()
                        if b=='Rows':
                            for m,key in enumerate(bands):
                                ss=count[count.band==key];nr=len(ss);h=.93-(m+.5)*.87/len(bands)
                                ax.text(.02,h,key,va='center',fontsize=7)
                                ax.text(.78,h,str(nr),va='center',ha='center',fontsize=8,color=('white' if nr else ink),bbox=dict(fc=('#00766b' if nr else '#dee6ec'),ec='none',pad=1))
                            continue
                        if b=='RGB' and not rgb:
                            ax.text(.5,.5,'N/A',ha='center');continue
                        image=color if b=='RGB' else cuts[b]
                        ax.imshow(image,origin='lower',extent=[-.66,.66,-.66,.66],cmap=mpl.colormaps['gray'].with_extremes(bad=bg),vmin=0,vmax=1,interpolation='nearest')
                        if paired and b!='RGB':
                            use=near&(t.band.to_numpy()==b)
                            ax.scatter(x1[use]-u0,x2[use]-v0,marker='s' if layer else 'o',s=28,facecolors='none',edgecolors=skycolors[layer],lw=.65)
                        for o in (0,1):
                            xy=([-.31,-.14],[0,0]);ax.plot(*xy[::1 if not o else -1],color='white',lw=.65)
                        ax.plot(-u0,-v0,'+',color='#ffdf20',ms=7,mew=1.1);ax.set(xlim=(-.66,.66),ylim=(-.66,.66))
            note=('Cyan: primary positions; coral: L4 positions. Same pixels and display limits. L4 counts: unambiguous same-exposure matches.' if paired else 'Each row represents a position group, not an identification. RGB is for display only.')
            fig.text(.025,.035,note,fontsize=9);fig.text(.025,.016,'Rows are catalog entries, not detection significance. CrowdScope positions are joint; individual measurements are not independent detections. Slate: unavailable.',fontsize=9)
            pdf.savefig(fig,dpi=200)
            if not start:fig.savefig(dest/(stem+'.png'),dpi=160)
            fig.clear()


def overview(dest,title,c,t,ref,pairs,radius):
    fig=Figure(figsize=(10,4.8),layout='constrained');axes=fig.subplots(1,2)
    for table,marker,label,color in [(t,'o',title,BLUE),(ref,'s','Archive L4',RED)]:
        if table is None:continue
        x,y=offsets(c,table);axes[0].scatter(x,y,marker=marker,s=17,edgecolors=color,facecolors='none',label=label,lw=.7)
    axes[0].plot(0,0,'k+',ms=8);axes[0].set(xlim=(-radius,radius),ylim=(-radius,radius),aspect='equal',xlabel='West offset (arcsec)',ylabel='North offset (arcsec)');axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=2,frameon=False)
    ax=axes[1]
    if pairs is not None:
        good=pairs[pairs.strict.astype(bool)]
        for b,g in good.groupby('band'):ax.scatter(g.l4_njy,g.ratio,label=b,s=9,alpha=.65)
        if len(good):ax.set_xscale('log');ax.set_yscale('log');ax.legend(frameon=False,ncol=2)
        else:ax.text(.5,.5,'No strict flux pairs',ha='center',transform=ax.transAxes)
        ax.axhline(1,color='k',ls='--',lw=.7);ax.set(xlabel='Archive L4 PSF flux (nJy)',ylabel='Primary / L4',title=f'Same-exposure pairs, S/N ≥ 5: {len(good)}')
    else:
        cnt=t.band.value_counts().sort_index();ax.bar(cnt.index,cnt.values,color=BLUE);ax.set(ylabel='Catalog rows',title=title)
    for ext in ['pdf','png']:fig.savefig(dest/('Overview.'+ext),dpi=190)
    fig.clear()


def render(out,o,paths,primary,reference,availability,*,coadd=False,preloaded=None):
    dest=Path(out)/'figures'/'unified';dest.mkdir(parents=True,exist_ok=False)
    center=SkyCoord(o.ra,o.dec,unit='deg');title=LABEL[o.method]+('  |  L3 coadds' if coadd else '  |  L2 exposures')
    im,axis,cov,stretch=preloaded if preloaded is not None else field(paths,center,o.radius,coadd)
    pd.DataFrame(cov).to_csv(dest/'coverage.csv',index=False);pd.DataFrame(stretch).to_csv(dest/'stretch.csv',index=False)
    cat,t=group(primary,center,o.match,o.method);cat.to_csv(dest/'Rank.csv',index=False);t.to_csv(dest/'entries.csv',index=False)
    ref=pairs=None
    if reference is not None:
        rcat,ref=group(reference,center,o.match,'l4');rcat.to_csv(dest/'L4_Rank.csv',index=False);ref.to_csv(dest/'L4_entries.csv',index=False)
        pairs=compare_frames(t,ref,availability,o);pairs.to_csv(dest/'pairs.csv',index=False)
    with mpl.rc_context(STYLE):
        overview(dest,title,center,t,ref,pairs,o.radius)
        if im and o.limit:
            images_pdf(dest,title,cat,t,center,im,axis,o.limit)
            if ref is not None:
                # Same base pixels even for the independently ranked L4 companion.
                refdir=dest/'L4';refdir.mkdir()
                images_pdf(refdir,'Archive L4  |  L2 exposures',rcat,ref,center,im,axis,o.limit)
                images_pdf(dest,title,cat,t,center,im,axis,o.limit,pairs,ref)
    stats=dict(status='COMPLETE' if im else 'TABLES_ONLY',directory='figures/unified',groups=len(cat),rows=len(t),
               images=sum(r['center_valid'] for r in cov) if coadd else len(cov),bands=sorted(im),shown=min(len(cat),o.limit) if im else 0,
               compared=pairs is not None,strict_pairs=int(pairs.strict.sum()) if pairs is not None else 0,
               primary=o.method,reference='same-exposure L4' if ref is not None else None,
               radius=o.radius,match=o.match,background='L3 weighted display' if coadd else 'L2 strict DQ display mean')
    (dest/'summary.json').write_text(json.dumps(stats,indent=2));print('Unified:',dest,flush=True);return stats


def render_coadd(out,o):
    import pyarrow.parquet as pq
    import roman_coord as coord
    if o.l4 is None:o.l4=o.l3.resolve().parent/'L4'
    if not o.l4.is_dir():raise ValueError('Missing L4 catalog directory')
    center=SkyCoord(o.ra,o.dec,unit='deg'); wanted={b.upper() for b in o.filters} if o.filters else coord.FILTERS
    paths=[p for p in o.l3.rglob('*_coadd.asdf') if coord.band(p,3) in wanted]
    fields=field(paths,center,o.radius,True);coverage=fields[2];tables=[]
    for row in coverage:
        if not row['center_valid']:continue
        name=row['file'];catalog=name.replace('_coadd.asdf','_cat.parquet');matches=list(o.l4.rglob(catalog))
        if len(matches)!=1:raise ValueError('Missing or duplicate catalog: '+catalog)
        pf=pq.ParquetFile(matches[0]);meta=pf.schema_arrow.metadata or {}
        if meta.get(b'roman.meta.image.filename',b'').decode().strip('"') not in [name,name[:-11]]:raise ValueError('L3/L4 identity mismatch')
        df=pf.read(columns=['ra','dec','label']+[k for k in FLAGS if k in pf.schema_arrow.names]).to_pandas()
        df=df[np.isfinite(df.ra)&np.isfinite(df.dec)].copy();df=df[center.separation(sky(df)).arcsec<=o.radius].copy()
        df['file']=name;df['band']=row['band'];df['catalog']=catalog;tables.append(df)
    if not tables:raise ValueError('No valid L3 parent at target')
    data=pd.concat(tables,ignore_index=True);data.to_csv(out/'catalog.csv',index=False)
    result={} if o.no_figures else render(out,o,paths,data,None,[],coadd=True,preloaded=fields)
    (out/'summary.json').write_text(json.dumps(dict(method='l4',level=3,status='COMPLETE',rows=len(data),unified=result),indent=2))


def replay(out,o,read_reference):
    from phot_report import fingerprint
    import phot_official as ref
    root=o.rank_from.resolve();meta=json.loads((root/'summary.json').read_text())
    if meta.get('method')!=o.method or meta.get('status') not in ('COMPLETE','PARTIAL') or meta.get('level')==3:
        raise ValueError('Expected a completed, matching single-method exposure run')
    if not np.allclose([meta['ra'],meta['dec'],meta['radius_arcsec']],[o.ra,o.dec,o.radius],rtol=0,atol=1e-9):
        raise ValueError('Center or radius mismatch')
    if not meta.get('science_hash') or fingerprint(root)!=meta['science_hash']:
        raise ValueError('Missing or changed input fingerprint')
    inp=pd.read_csv(root/'inputs.csv');primary=pd.read_csv(root/'photometry.csv',float_precision='round_trip')
    log=[dict(file=f,status='archive') for f in inp.file]
    if o.local or o.method=='l4':paths=ref.backgrounds(o,log)
    else:paths=[str(Path(p).resolve()) for p in inp.path.dropna() if Path(p).is_file()]
    if {Path(p).name for p in paths}!=set(inp.file):raise ValueError('Supply all original L2 via --local')
    out.mkdir(parents=True,exist_ok=True)
    summary=dict(method=o.method,replayed=str(root),science_hash=meta['science_hash'],source_tables={},status='FAILED')
    try:
        reference,log=(None,[]) if o.method=='l4' or o.no_l4_compare else read_reference(o,out,paths,None,summary)
        summary['unified']=render(out,o,paths,primary,reference,log)
        summary['status']='COMPLETE'
    finally:
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
