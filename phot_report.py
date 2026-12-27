"""Science-first WFI reports. Never rerun a fit or query an archive here."""
from pathlib import Path
import hashlib
import tempfile
import json
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages

STYLE={'font.family':'STIXGeneral','font.size':9,'mathtext.fontset':'stix','axes.linewidth':.7,
       'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
       'ytick.right':True,'xtick.minor.size':1.8,'ytick.minor.size':1.8,'axes.grid':False}
BLUE='#285b95'


def fingerprint(out):
    files=[out/name for name in ('inputs.csv','catalog.csv','photometry.csv')]
    files+=sorted((out/'crowdscope').glob('*.npz'))
    files+=sorted((out/'crowdscope').glob('*.csv'))
    files+=sorted((out/'comparison').glob('*.csv'))
    digest=hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(out)).encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1048576),b''):digest.update(chunk)
    return digest.hexdigest()


def save(fig,dest,key):
    for suffix in ('.pdf','.png'):
        fig.savefig(dest/(key+suffix),dpi=300)
    fig.clear()


def positions(dest,cat,summary,blind):
    center=SkyCoord(summary['ra'],summary['dec'],unit='deg')
    names=('ra','dec') if blind else ('official_ra','official_dec')
    lon,lat=center.spherical_offsets_to(SkyCoord(cat[names[0]],cat[names[1]],unit='deg'))
    fig=Figure(figsize=(7.1,3.6),layout='constrained');a,b=fig.subplots(1,2)
    radius=summary['radius_arcsec'];a.set_aspect('equal')
    a.add_patch(mpl.patches.Circle((0,0),radius,fill=False,ls='--',color='.5',lw=.7))
    a.scatter(lon.arcsec,lat.arcsec,s=6,facecolors='none',edgecolors=BLUE,lw=.55)
    a.plot(0,0,'+',color='firebrick');a.set(xlim=(1.07*radius,-1.07*radius),ylim=(-1.07*radius,1.07*radius),
        xlabel='East offset (arcsec)',ylabel='North offset (arcsec)',title='CrowdScope positions' if blind else 'Exposure catalog positions')
    a.minorticks_on()
    if blind:
        b.hist(cat.distance_arcsec,bins=np.linspace(0,radius,16),color=BLUE,histtype='step')
        b.set(xlabel='Distance from target (arcsec)',ylabel='Candidates per bin',title='Radial counts (not surface density)')
    else:
        bands=sorted(cat.band.unique())
        for i,k in enumerate(bands):
            z=cat[cat.band==k];b.scatter(z.distance_arcsec,z.psf_flux/1000,s=8,label=k,alpha=.7)
        b.set_yscale('symlog',linthresh=.1);b.set(xlabel='Distance from target (arcsec)',ylabel='PSF flux density (µJy)',title='Per-exposure measurements')
        if bands:b.legend(frameon=False,fontsize=8)
    save(fig,dest,'Positions')


def ratios(dest,key,t,bands,left,right,xcol,ycol):
    fig=Figure(figsize=(7.1,3.45),layout='constrained');a,b=fig.subplots(1,2)
    good=t[t.strict==True]
    if len(good):
        x,y=good[xcol]/1000,good[ycol]/1000
        lo,hi=min(x.min(),y.min())*.78,max(x.max(),y.max())*1.28
        a.loglog([lo,hi],[lo,hi],ls='--',lw=.7,color='.5')
        a.scatter(x,y,s=7,color='k',alpha=.6);a.set(xlim=(lo,hi),ylim=(lo,hi))
    else:a.text(.5,.5,'No strict pairs',ha='center',transform=a.transAxes)
    a.set(xlabel=left+' (µJy)',ylabel=right+' (µJy)',title='Same-exposure PSF photometry')
    b.axhline(1,ls='--',lw=.7,color='.45');ticks=[]
    for i,k in enumerate(bands):
        v=good.loc[good.band==k,'ratio'].to_numpy();ticks.append(f'{k}\n{len(v)}')
        if len(v):
            offset=np.linspace(-.14,.14,len(v)) if len(v)>1 else 0
            b.scatter(i+offset*np.ones(len(v)),v,facecolors='none',edgecolors=BLUE,s=9,lw=.6)
            b.plot([i-.21,i+.21],[np.median(v)]*2,lw=1.5,color='firebrick')
    b.set_xticks(range(len(bands)),ticks,fontsize=8);b.set(xlabel='Filter and strict pair count',ylabel=right+' / '+left,title='Individual pairs and medians')
    save(fig,dest,key)


def curves(root,dest,cat,phot,manifest):
    frames=manifest.sort_values(['band','file']);files=frames.file.tolist()
    labels={name:f'R{i+1:02d}' for i,name in enumerate(files)}
    frames.assign(frame=frames.file.map(labels))[['frame','band','file']].to_csv(dest/'frames.csv',index=False)
    refs=phot.reference.unique() if 'reference' in phot else []
    with PdfPages(dest/'Fluxes.pdf') as pdf:
        for start in range(0,len(cat),6):
            fig=Figure(figsize=(7.1,8.4),layout='constrained');axes=fig.subplots(3,2).ravel()
            for ax in axes:ax.set_visible(False)
            for ax,row in zip(axes,cat.iloc[start:start+6].itertuples()):
                ax.set_visible(True);d=phot[phot.source_id==row.source_id]
                x=np.arange(len(files));ax.axhline(0,color='.6',lw=.5,ls=':')
                def series(g,k,e,color,marker,offset,label):
                    g=g.set_index('file').reindex(files);ok=np.isfinite(g[k])&np.isfinite(g[e])&(g[e]>0)
                    if ok.any():ax.errorbar(x[ok]+offset,g.loc[ok,k]/1000,yerr=g.loc[ok,e]/1000,fmt=marker,color=color,
                        ms=3.6,mfc=color if marker=='o' else 'none',elinewidth=.7,capsize=1.4,label=label)
                series(d[d.flag=='OK'].drop_duplicates('file'),'flux_njy','err_njy','black','o',-.13,'CrowdScope')
                for j,key in enumerate(refs):
                    g=d[(d.reference==key)&(d.status=='mutual')&(~d.ambiguous)&(d.psf_flags==0)]
                    for origin,group in g.groupby('origin'):
                        series(group,'psf_flux','psf_flux_err',BLUE if origin=='archive' else '#bc462c',
                               's' if origin=='archive' else '^',.02+.14*j,'L4' if origin=='archive' else 'Rerun')
                step=max(1,int(np.ceil(len(files)/8)));ax.set_xticks(x[::step],[labels[k] for k in files[::step]],fontsize=7)
                ax.set(xlim=(-.55,len(files)-.45),ylabel='Flux density (µJy)',title=f"{getattr(row,'display',row.source_id)}    {row.distance_arcsec:.3f} arcsec")
                if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7,frameon=False)
            fig.supxlabel('Exposure index (frames.csv); signed fluxes and formal errors',fontsize=9)
            pdf.savefig(fig)
            if start==0:fig.savefig(dest/'Fluxes.png',dpi=300)
            fig.clear()


def report(root,dest,s,limit,selection=None,interval=None):
    method=s.get('method','dual');blind=method not in ('l4','official','reference')
    cat=pd.read_csv(root/'catalog.csv',float_precision='round_trip');t=pd.read_csv(root/'photometry.csv')
    frames=pd.read_csv(root/'inputs.csv');bands=sorted(frames.band.unique())
    if blind:
        from phot_rank import ranked,attach
        cat=ranked(cat);t=attach(t,cat)
    if interval:
        if not blind:raise ValueError('No CrowdScope ranks in this run')
        lo,hi=interval
        shown=cat[cat.distance_arcsec.between(lo,s['radius_arcsec'] if hi is None else hi)].iloc[:limit].copy()
        if shown.empty:raise ValueError('No candidates in the requested interval or zero limit')
        limit=len(shown)
    if selection:
        from phot_named import choose, Details
        if not blind:raise ValueError('This run has no CrowdScope source IDs')
        shown=choose(cat,selection)
        limit=len(shown)
        details=Details(shown)
    dig=fingerprint(root)
    if s.get('science_hash',dig)!=dig:raise ValueError('Science input fingerprint changed')
    s['science_hash']=dig
    if blind:cat.to_csv(dest/'rank_map.csv',index=False)
    with mpl.rc_context(STYLE):
        positions(dest,cat,s,blind)
        if 'strict' in t:
            if 'reference' not in t:t['reference']='dual'
            for k,g in t.groupby('reference'):
                label={'dual':'Reference','official':'Rerun','l4':'L4'}[k]
                ratios(dest,'PSF_'+k,g,bands,label,'CrowdScope','psf_flux','flux_njy')
            if method=='all':
                r=pd.read_csv(root/'comparison'/'l4_vs_rerun.csv')
                ratios(dest,'PSF_l4_vs_rerun',r,bands,'L4','Rerun','l4_njy','rerun_njy')
        if blind and limit:
            import phot_stack,phot_atlas
            if not selection and not interval:shown=cat.iloc[:limit].copy()
            shown.to_csv(dest/'selected_catalog.csv',index=False)
            stack=phot_stack.build(root,s['ra'],s['dec'],shown.source_id.tolist(),dest,details if selection else None)
            phot_atlas.render(dest,shown,s['ra'],s['dec'])
            curves(root,dest,shown,t,frames)
            if selection:details.export(root,dest,stack,t)
    outputs={p.name:p.stat().st_size for p in dest.iterdir() if p.is_file()}
    if not all(outputs.values()):raise ValueError('Empty report file')
    (dest/'atlas.json').write_text(json.dumps(dict(status='PASS',method=method,science_hash=dig,
        displayed=min(limit,len(cat)) if blind else 0,files=outputs),indent=2))


def redraw(out,o):
    s=json.loads((out/'summary.json').read_text())
    if s['status'] not in ('COMPLETE','PARTIAL') or (s['ra'],s['dec'])!=(o.ra,o.dec):
        raise ValueError('Require a completed run at the same coordinates')
    if o.method!='dual' and s.get('method','dual')!=o.method:raise ValueError('Method differs from original run')
    dest=Path(tempfile.mkdtemp(dir=out,prefix='plots_'))
    report(out,dest,s,o.limit,o.selection,o.interval)
    print('Redrawn without fitting:',dest)