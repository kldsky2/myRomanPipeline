"""Target follow-up on measured rows only; stamps are display products."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import chi2

STYLE = {'figure.constrained_layout.h_pad':.12,'figure.constrained_layout.w_pad':.12,'font.family':'STIXGeneral','font.size':10,'axes.linewidth':.7,'pdf.fonttype':42,
         'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
         'xtick.minor.size':1.8,'ytick.minor.size':1.8,'axes.grid':False}
BLUE = '#285b95'


def stats(g):
    # Duplicate timestamps cannot be counted as independent visits.
    r = dict(n_rows=len(g), n_valid=0, n_times=0, mean_njy=np.nan,formal_err_njy=np.nan,
             span_days=np.nan, min_njy=np.nan,max_njy=np.nan, last_minus_first_njy=np.nan,
             delta_err_njy=np.nan,chi2_const=np.nan,dof=0,p_formal=np.nan,flag='NO_VALID')
    t=g[g.usable].sort_values('mjd')
    if not len(t):return r
    r.update(n_valid=len(t), n_times=t.mjd.nunique(), span_days=t.mjd.max()-t.mjd.min())
    if r['n_times']!=len(t):
        r.update(flag='DUPLICATE_TIME');return r
    f=t.flux_njy.to_numpy(float);e=t.err_njy.to_numpy(float)
    w=(e.min()/e)**2; mu=np.average(f,weights=w)
    r.update(mean_njy=mu,formal_err_njy=e.min()/np.sqrt(w.sum()),min_njy=f.min(),max_njy=f.max(),flag='SINGLE')
    if len(t)>1:
        q=np.sum(((f-mu)/e)**2);df=len(t)-1
        r.update(chi2_const=q,dof=df,p_formal=chi2.sf(q,df) or np.nan,p_underflow=bool(chi2.sf(q,df)==0),flag='FORMAL_ONLY',
                 last_minus_first_njy=f[-1]-f[0],delta_err_njy=np.hypot(e[0],e[-1]))
    return r


def series(name,g,bands):
    if not g.usable.any():return unavailable(name,'Light curve',bands,[f'0 / {sum(g.band==b)}' for b in bands])
    fig=Figure(figsize=(7.1,1.55*len(bands)+.8),layout='constrained')
    axes=fig.subplots(len(bands),1,sharex=True,squeeze=False)[:,0]
    t=g.loc[g.usable,'mjd']; zero=int(np.floor(t.min())) if len(t) else 0
    fig.suptitle(f'{name}   |   Fixed-position measurements (formal errors)')
    for ax,b in zip(axes,bands):
        d=g[g.band==b];a=d[d.usable]
        ax.set_title(f'{b}   {len(a)}/{len(d)} usable',loc='left',fontsize=9)
        if len(a):
            ax.errorbar(a.mjd-zero,a.flux_njy,yerr=a.err_njy,fmt='o',ms=3.8,color='k',capsize=1.7,lw=.8)
            ax.margins(y=.38,x=.07)
        else:ax.text(.5,.45,'No usable measurements',ha='center',transform=ax.transAxes)
        ax.minorticks_on();ax.set_ylabel('Flux (nJy)')
    axes[-1].set_xlabel(f'MJD (UTC) - {zero} (days)' if len(t) else 'MJD (days)')
    return fig


def spectrum(name,s):
    if not any(r['n_valid'] for r in s):return unavailable(name,'SED: band fluxes',[r['band'] for r in s],[f"{r['n_valid']} / {r['n_rows']}" for r in s])
    fig=Figure(figsize=(6,3.4),layout='constrained');ax=fig.subplots()
    for j,row in enumerate(s):
        if np.isfinite(row['mean_njy']):
            ax.errorbar(j,row['mean_njy'],yerr=row['formal_err_njy'],fmt='o',color=BLUE,capsize=2,ms=4,lw=.8)
        else:ax.text(j,.5,'N/A',ha='center',transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(s)),[r['band'] for r in s]);ax.set_xlim(-.6,len(s)-.4)
    ax.set_ylabel('Weighted mean flux (nJy)');ax.set_xlabel('Filter (not necessarily simultaneous)')
    ax.set_title(f'{name}   |   Band measurements, not corrected for extinction')
    return fig


def stamps(g,out):
    for row in g.itertuples():
        if pd.isna(row.stamp) or not str(row.stamp): continue
        yield np.load(out/row.stamp,allow_pickle=False)


def show(ax,img,lim):
    ax.set(xticks=[],yticks=[],facecolor='.65')
    if img is None:ax.text(.5,.5,'No stamp',ha='center',transform=ax.transAxes);return
    y,x=(np.array(img.shape)-1)/2
    ax.imshow(img,origin='lower',interpolation='nearest',cmap='gray',vmin=lim[0],vmax=lim[1])
    for dx,dy in [(0,1),(1,0),(0,-1),(-1,0)]:
        rr=np.array([.1,.4])/.11
        ax.plot(x+dx*rr,y+dy*rr,color='red',lw=.55)


def unavailable(name, title, labels, counts):
    fig=Figure(figsize=(7.1,3.25));fig.text(.07,.86,f'{name}    /    {title}',fontsize=14)
    fig.text(.07,.71,'No usable measurements',fontsize=12,color='#9b4129')
    fig.text(.07,.60,'No flux or upper limit can be inferred. Counts below show usable / total exposures.')
    for j,(b,n) in enumerate(zip(labels,counts)):
        x=.07+(j%5)*.185;y=.43-(j//5)*.19
        fig.text(x,y,b,color=BLUE,fontsize=11);fig.text(x,y-.085,n)
    return fig


def images(name,g,bands,out,overlay=None):
    # Display-only pixel means. Never stack rejected fluxes into the science table.
    from matplotlib.colors import AsinhNorm
    groups=[]
    for band in bands:
        rows=g[g.band==band].sort_values(['mjd','file'])
        cells=[]; stack=[]
        for _,r in rows.iterrows():
            a=np.load(out/r.stamp,allow_pickle=False) if pd.notna(r.stamp) and r.stamp else None
            if a is not None and np.isfinite(a).any():stack.append(a)
            cells.append((r,a))
        avg=None;norm=None
        if stack:
            cube=np.ma.masked_invalid(np.stack(stack).astype(float));avg=cube.mean(axis=0).filled(np.nan)
            pix=cube.compressed();lo,hi=np.percentile(pix,[2,99.96]);mid=np.median(pix)
            width=max(1.4826*np.median(abs(pix-mid))*3,(hi-lo)/500,1e-10)
            norm=AsinhNorm(linear_width=width,vmin=lo,vmax=max(hi,lo+width))
        groups.append((band,cells,avg,len(stack),norm))
    most=max(1,max(len(t[1]) for t in groups));cols=min(5,most);n=len(groups)
    for start in range(0,most,cols):
        w=max(5.0,1.27*(cols+1)+.78);h=1.57*n+1.02
        fig=Figure(figsize=(w,h));fig.text(.06,.0+1-.27/h,f'{name}    /    Individual exposures and mean stack',fontsize=11)
        fig.text(.06,1-.45/h,'MJD (UTC)     |     North up, east left     |     0.11 arcsec/pixel',fontsize=8)
        for i,(band,cells,avg,count,norm) in enumerate(groups):
            y=1-(.94+i*1.57+1.18)/h
            fig.text((.10+(w-1.27*(cols+1)-.78)/2)/w,y+.59/h,band,va='center',color=BLUE,fontsize=9,weight='bold')
            for j in range(cols+1):
                last=j==cols
                if not last and start+j>=len(cells):continue
                ax=fig.add_axes([(.66+(w-1.27*(cols+1)-.78)/2+j*1.27+(.08 if last else 0))/w,y,1.18/w,1.18/h])
                if last:
                    a=avg;title=f'Mean ({count}/{len(cells)})'
                else:
                    r,a=cells[start+j];title=f'{r.mjd:.5f}' if np.isfinite(r.mjd) else 'Time unavailable'
                ax.set_title(title,fontsize=8.5,pad=3,color=BLUE if last else 'black')
                ax.set(xticks=[],yticks=[],facecolor='.70')
                if a is None:
                    msg='No coverage' if not last and r.status=='NO_COVERAGE' else 'No stamp'
                    ax.set_facecolor('#eff1f3');ax.text(.5,.5,msg,ha='center',va='center',fontsize=8)
                else:
                    show(ax,a,(None,None));ax.images[0].set_norm(norm)
                if overlay is not None and a is not None:
                    rows=overlay[overlay.band==band]
                    if last:
                        rows=rows[rows.file.isin([rec.file for rec,img in cells if img is not None])]
                    else:rows=rows[rows.file==r.file]
                    ok=rows[rows.status=='OK']
                    ax.set_autoscale_on(False)
                    if len(ok):
                        ax.scatter(ok.x,ok.y,s=32,facecolors='none',edgecolors='#00ecf5',linewidths=.65,zorder=1.8)
                    if not last:
                        label=f'L4: {len(ok)}' if len(ok) else ({'NO_SOURCE':'L4: 0','NO_MATCH':'No L4'}.get(rows.iloc[0].status,'L4 error') if len(rows) else 'No L4')
                    else:
                        ncat=rows.loc[rows.status.isin(['OK','NO_SOURCE']),'file'].nunique()
                        label=f'L4: {ncat}/{count} frames'
                    ax.text(.035,.04,label,ha='left',va='bottom',transform=ax.transAxes,
                            color='#00ecf5',fontsize=6.6,bbox=dict(facecolor='black',edgecolor='none',alpha=.7,pad=1.0))
                if not last:
                    detector=str(r.get('detector','')).strip().upper()
                    if not re.fullmatch(r'WFI(?:0[1-9]|1[0-8])',detector):
                        found=re.search(r'(?i)(?:^|_)(wfi0[1-9]|wfi1[0-8])(?:_|\.)',Path(str(r.file)).name)
                        detector=found[1].upper() if found else 'WFI ?'
                    ax.text(.963,.962,detector,ha='right',va='top',transform=ax.transAxes,
                            color='white',fontsize=7.2,bbox=dict(facecolor='black',edgecolor='none',alpha=.68,pad=1.1))
                for sp in ax.spines.values():sp.set_color(BLUE if last else '.35')
        fig.text(.06,.17/h,'Display only, including flagged frames. Gray: masked. Mean: available stamps / exposures.',fontsize=7.5)
        if overlay is not None:
            fig.text(.06,1-.605/h,'Cyan: L4 detections per frame; mean: all available frame catalogs. Red: target.',fontsize=7.5)
        yield 'Images',fig


def discovery(out, folder, name, g, r):
    """Keep original SFFT evidence distinct from remeasurement on native frames."""
    if folder is None or not (folder/'run.json').is_file():return None
    try:meta=json.loads((folder/'run.json').read_text())
    except (OSError,ValueError):return None
    pair=meta.get('settings',{}).get('pair')
    if not isinstance(pair,list) or len(pair)!=2:return None
    fig=Figure(figsize=(7.1,4),layout='constrained');fig.suptitle(f'{name}   |   Discovery exposures, not independent confirmation')
    group=[];data=[];notes=[]
    for file in pair:
        q=g[g.file.map(lambda v:Path(str(v)).name==Path(file).name)]
        group.append(q.iloc[0] if len(q)==1 else None)
        data.append(next(stamps(q,out),None) if len(q)==1 else None)
    pixels=[v[np.isfinite(v)] for v in data if v is not None and np.isfinite(v).any()]
    lim=np.percentile(np.concatenate(pixels),[1,99.85]) if pixels else (0,1)
    for i,tag in enumerate(('A','B')):
        ax=fig.add_subplot(1,3,i+1);show(ax,data[i],lim)
        if data[i] is None:ax.texts[0].set_text('Unavailable')
        q=group[i];ax.set_title(tag if q is None else f'{tag}   {q.band}   {q.mjd:.5f}')
        if q is not None:ax.set_xlabel(f'{q.flux_njy:.3g} +/- {q.err_njy:.2g} nJy' if q.usable else str(q.status))
    ax=fig.add_subplot(1,3,3);ax.axis('off')
    for key in ('match','ab_score','ba_score','ab_delta_njy','ba_delta_njy'):
        val=getattr(r,key,None)
        if val is not None:notes.append(key+': '+(f'{val:.4g}' if isinstance(val,float) else str(val)))
    if all(q is not None and q.usable for q in group) and group[0].band==group[1].band:
        d=group[1].flux_njy-group[0].flux_njy
        notes.append(f'Native B - A: {d:.4g} nJy')
        if pd.notna(pd.to_numeric(getattr(r,'ab_score',None),errors='coerce')) and float(r.ab_score)*d<0:notes.append('Check sign mismatch')
    else:notes.append('Native comparison unavailable')
    ax.text(.01,.5,'\n'.join(notes),va='center',fontsize=9)
    return fig


@mpl.rc_context(STYLE)
def plot_grids(run,dest,l4=None):
    """Read frozen stamps, never update run photometry or replace an existing atlas."""
    import tempfile
    run=run.resolve(strict=True)
    if dest.exists():raise ValueError('Output already exists: '+str(dest))
    c=pd.read_csv(run/'Candidates.csv',dtype={'id':str})
    p=pd.read_csv(run/'Photometry.csv',dtype={'id':str})
    p['band']=p.band.fillna('Unknown')
    info=json.loads((run/'run.json').read_text())
    if not np.isclose(info['stamp_arcsec_per_pixel'],.11):raise ValueError('Expected 0.11 arcsec/pixel stamps')
    for path in p.stamp.dropna():
        if not (run/path).resolve(strict=True).is_relative_to(run):raise ValueError('External stamp path')
    overlay=None
    if l4:
        from target_l4 import project
        overlay=project(Path(l4).resolve(strict=True),run)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        work=Path(work)
        if overlay is not None:overlay.to_csv(work/'L4_entries.csv',index=False)
        for label,table in [('Images',None)]+([('Images_L4',overlay)] if l4 else []):
            with PdfPages(work/(label+'.pdf')) as pdf:
                for name in c.id:
                    if not re.fullmatch('[A-Za-z0-9_-]+',name):raise ValueError('Invalid target ID')
                    folder=work/name;folder.mkdir(exist_ok=True)
                    g=p[p.id==name];bands=sorted(g.band.unique())
                    sub=None if table is None else table[table.id==name]
                    with PdfPages(folder/(label+'.pdf')) as single:
                        for i,(_,fig) in enumerate(images(name,g,bands,run,sub),1):
                            single.savefig(fig);pdf.savefig(fig)
                            fig.savefig(folder/(label+('' if i==1 else '_'+str(i))+'.png'),dpi=300)
                            fig.clear()
        if l4:
            panels=[]
            for name in c.id:
                for png in sorted((work/name).glob('Images_L4*.png'),key=lambda p:len(p.name)):
                    annotated=png.relative_to(work).as_posix()
                    plain=annotated.replace('Images_L4','Images')
                    panels.append(f'<img alt="{name}" src="{annotated}" data-on="{annotated}" data-off="{plain}">')
            (work/'index.html').write_text("""<!doctype html><meta charset="utf-8"><title>Roman | L4</title>
<style>body{font:15px system-ui;margin:0;background:#eef1f4}header{position:sticky;top:0;background:white;padding:14px;border-bottom:1px solid #ccc}img{display:block;max-width:100%;width:840px;margin:12px auto}a{margin-left:18px;color:#174574}</style>
<header><label><input type="checkbox" checked onchange="for(const im of document.images)im.src=this.checked?im.dataset.on:im.dataset.off"> 显示 L4 源表</label>
<a href="Images.pdf">原图</a><a href="Images_L4.pdf">叠加图</a><a href="L4_entries.csv">源表明细</a>
<div>青圈：本帧 L4 源位置。红十字：差分候选。No L4：缺表。L4: 0：图内无源。最右列汇集同带各帧标记，可能重复。</div></header>"""+''.join(panels),encoding='utf8')
        (work/'plot.json').write_text(json.dumps(dict(run=str(run),l4=str(Path(l4).resolve()) if l4 else None,
            stack='Overplot all contributing exposure catalogs; not independent mean detections',
            frames='Same exposure only; no external queries'),indent=2))
        work.rename(dest)
    print('Exposure grids:',dest)


@mpl.rc_context(STYLE)
def render(out, *, cached=False):
    out=Path(out);c=pd.read_csv(out/'Candidates.csv',dtype={'id':str});p=pd.read_csv(out/'Photometry.csv',dtype={'id':str})
    for k in ('flux_njy','err_njy','mjd'):p[k]=pd.to_numeric(p[k],errors='coerce')
    p['band']=p.band.fillna('Unknown');p['usable']=p.status.eq('PASS') & np.isfinite(p[['flux_njy','err_njy','mjd']]).all(axis=1) & (p.err_njy>0)
    origin=json.loads((out/'run.json').read_text()).get('origin',{})
    source=Path(origin['rank']).parent if origin.get('rank') else None
    frozen=pd.read_csv(out/'BandStats.csv') if cached else None
    summary=[]; links=[]; psf_stats=[]
    with PdfPages(out/'Candidates.pdf') as book, PdfPages(out/'Images.pdf') as gallery, PdfPages(out/'Lightcurve.pdf') as lc, PdfPages(out/'SED.pdf') as sed:
        for r in c.itertuples():
            name=r.id
            if not re.fullmatch('[A-Za-z0-9_-]+',name):raise ValueError('Unsafe target ID')
            folder=out/name;folder.mkdir(exist_ok=True)
            g=p[p.id==name].sort_values(['band','mjd','file']);bands=sorted(g.band.unique()) or ['Unknown']
            if not cached:g.to_csv(folder/'Photometry.csv',index=False)
            s=frozen[frozen.id==name].to_dict('records') if cached else [dict(id=name,band=b,**stats(g[g.band==b])) for b in bands]
            summary.extend(s)
            if not cached:pd.DataFrame(s).to_csv(folder/'Variability.csv',index=False)
            with PdfPages(folder/'Report.pdf') as pdf, PdfPages(folder/'Exposure.pdf') as exposures, PdfPages(folder/'Images.pdf') as atlas:
                def save(label,fig):
                    fig.savefig(folder/(label+'.pdf'));fig.savefig(folder/(label+'.png'),dpi=300)
                    if label in ('Lightcurve','SED'):
                        (lc if label=='Lightcurve' else sed).savefig(fig)
                        pdf.savefig(fig);book.savefig(fig)
                    fig.clear()
                for page,(_,fig) in enumerate(images(name,g,bands,out),1):
                    for f in (exposures,atlas,gallery,pdf,book):f.savefig(fig)
                    fig.savefig(folder/('Images.png' if page==1 else f'Images_{page}.png'),dpi=300)
                    fig.clear()
                if not cached:
                    pair=discovery(out,source,name,g,r)
                    if pair is not None:save('Difference',pair)
                save('Lightcurve',series(name,g,bands));save('SED',spectrum(name,s))
                if 'psf_status' in g and g.psf_status.eq('OK').any():
                    fit=g.copy()
                    fit['flux_njy']=pd.to_numeric(g.psf_njy,errors='coerce')
                    fit['err_njy']=pd.to_numeric(g.psf_err_njy,errors='coerce')
                    fit['usable']=fit.usable & fit.psf_status.eq('OK') & np.isfinite(fit.flux_njy) & np.isfinite(fit.err_njy) & (fit.err_njy>0)
                    ss=[dict(id=name,band=b,**stats(fit[fit.band==b])) for b in bands]
                    psf_stats.extend(ss)
                    save('PSF_Lightcurve',series(name+'   PSF amplitude',fit,bands))
                    save('PSF_SED',spectrum(name+'   PSF amplitude',ss))
            links.append(f'<tr><td><a href="{name}/Report.pdf">{name}</a></td><td>{r.ra:.8f}</td><td>{r.dec:.8f}</td><td>{int(g.usable.sum())}/{len(g)}</td><td>'+ ' · '.join(f'<a href="{name}/{k}">{k.split(".")[0]}</a>' for k in ['Images.pdf','Lightcurve.pdf','SED.pdf','Photometry.csv','Variability.csv'])+'</td></tr>')
    if not cached and psf_stats:pd.DataFrame(psf_stats).to_csv(out/'PSF_BandStats.csv',index=False)
    if not cached:pd.DataFrame(summary).to_csv(out/'BandStats.csv',index=False)
    (out/'index.html').write_text('<meta charset="utf-8"><title>Fixed-position follow-up</title><style>body{font:16px system-ui;margin:4%;color:#182942}td,th{padding:10px;text-align:left;border-bottom:1px solid #ccc}a{color:#145892}</style><h2>Fixed-position follow-up</h2><p>Signed aperture measurements (no total-flux correction), not confirmed detections. Stamps include flagged frames for inspection. Check masks, neighbors and discovery residuals. The SED is not simultaneous. Constant-flux tests assume independent formal errors; no trials or selection correction. Duplicate times suppress summaries.</p><p><a href="Candidates.pdf">Combined atlas</a> · <a href="Images.pdf">Exposure grids</a> · <a href="Lightcurve.pdf">Light curves</a> · <a href="SED.pdf">SEDs</a> · <a href="Candidates.csv">Positions</a> · <a href="Photometry.csv">All measurements</a> · <a href="BandStats.csv">Band statistics</a> · <a href="run.json">Run settings</a></p><table><tr><th>ID</th><th>RA</th><th>Dec</th><th>Usable</th><th>Products</th></tr>'+''.join(links)+'</table>',encoding='utf8')