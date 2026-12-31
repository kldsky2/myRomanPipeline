"""Render the frozen diagnostic triage. No scientific photometry is inferred."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from target_report import STYLE


def tile(ax,a,title,diverge=False,scale=None):
    ax.set(xticks=[],yticks=[],facecolor='.74');ax.set_title(title,fontsize=9)
    if a is None or not np.isfinite(a).any():
        ax.text(.5,.5,'Unavailable',ha='center',va='center',transform=ax.transAxes);return
    if diverge:
        lim=scale or max(np.nanmax(abs(a)),1e-8)
        ax.imshow(a,origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
    else:
        ax.imshow(a,origin='lower',cmap='gray',vmin=scale[0],vmax=scale[1],interpolation='nearest')
    y,x=(np.array(a.shape)-1)/2
    ax.plot([x-4,x],[y,y-4],'o',ms=2,mec='k',mew=.2,mfc='#00ff94')


def limits(*images):
    a=[im[np.isfinite(im)] for im in images if im is not None and np.isfinite(im).any()]
    return np.percentile(np.concatenate(a),[1,99.9]) if a else (0,1)


def fmt(v):return f'{v:.3g}' if pd.notna(v) else '--'


@mpl.rc_context(STYLE)
def render(out,p,v,g,rep,info):
    out=Path(out); links=[]
    with PdfPages(out/'Vetting.pdf') as pdf:
        for page,row in enumerate(v.itertuples(),1):
            data=g[g.id==row.id].sort_values('mjd');n=len(data)
            fig=Figure(figsize=(8.2,10.6+.18*max(0,n-5)),layout='constrained')
            gs=fig.add_gridspec(6,4,height_ratios=[.56,1,1,1,.24,.45+.1*n]);head=fig.add_subplot(gs[0,:]);head.axis('off')
            head.text(.01,.87,f'{row.id}    {info["band"]}    |    {row.ra:.7f}, {row.dec:.7f}    |    Discovery atlas p. {row.atlas_page}',fontsize=12)
            import textwrap
            head.text(.01,.57,textwrap.fill(row.flags.replace(';',' / ')+f'   R = {fmt(row.reverse_ratio)}',86),fontsize=8.2,va='top',color='#922b24')
            path=out/'replay'/(row.id+'.npz');q=rep[rep.id==row.id]
            panels={}
            if path.exists():
                with np.load(path) as z:panels=dict(z)
            ll=limits(panels.get('A'),panels.get('B'))
            lim=max([np.nanmax(abs(panels[k])) for k in ['AB','BA'] if k in panels] or [1])
            for j,k in enumerate(['A','B','AB','BA']):
                title=k+'  (sky grid)'
                if j>=2:
                    measure=q[q.direction==k.lower()];dip=measure.iloc[0].get('dipole') if len(measure) else None
                    title=k+'   balance: '+fmt(dip)
                tile(fig.add_subplot(gs[1,j]),panels.get(k),title,j>=2,lim if j>=2 else ll)
            for i,role in enumerate(['A','B'],2):
                frame=data[data.role==role];imgs={}
                if len(frame) and pd.notna(frame.iloc[0].stamp) and frame.iloc[0].stamp:
                    with np.load(out/frame.iloc[0].stamp) as z:imgs=dict(z)
                lim0=limits(imgs.get('image'))
                for j,k in enumerate(['image','mask','model','residual']):
                    label=['native SCI','excluded pixels','empirical PSF','residual'][j]
                    tile(fig.add_subplot(gs[i,j]),imgs.get(k),role+': '+label,j==3,(0,1) if j==1 else None if j==3 else lim0)
            ax=fig.add_subplot(gs[4,:]);ax.axis('off');ax.text(0,.65,'Green dots bracket the center. Native detector axes below the sky grid. White mask = excluded. Gray = unavailable.',fontsize=8)
            ax.text(0,.05,'Diagnostic contrast is not a calibrated significance. HOLD is not valid photometry. L4 distances are not associations.',fontsize=8)
            ax=fig.add_subplot(gs[5,:]);ax.axis('off')
            cols=['Role','MJD UTC','WFI','Quality','Contrast','Stars','Offset (px)','Residual','L4 (arcsec)']
            entries=[[f.role,f'{f.mjd:.6f}',f.detector,f.status,fmt(f.diagnostic_snr),str(f.controls),fmt(f.offset_px),fmt(f.residual_fraction),fmt(getattr(f,'nearest_arcsec',None))] for f in data.itertuples()]
            tab=ax.table(cellText=entries,colLabels=cols,colWidths=[.08,.16,.09,.16,.1,.075,.11,.1,.12],loc='center',cellLoc='center',edges='horizontal');tab.auto_set_font_size(False);tab.set_fontsize(8)
            for cell in tab.get_celld().values():cell.set_linewidth(.35)
            pdf.savefig(fig,dpi=180);fig.savefig(out/(row.id+'.png'),dpi=160);fig.clear()
            links.append(f'<tr><td><a href="{row.id}.png">{row.id}</a></td><td>{row.bright_role}</td><td>{fmt(row.reverse_ratio)}</td><td>{row.psf_flag}</td><td>{row.flags}</td></tr>')
    (out/'index.html').write_text('<meta charset="utf-8"><title>Roman vet</title><style>body{font:16px system-ui; margin:4%}td,th{border-bottom:1px solid #ccc;text-align:left;padding:8px}a{color:#285b95}</style><h2>差分候选核查 · '+info['band']+'</h2><p>仅作诊断，不是确认名单。点击编号查看原图、双向差分、掩膜与同场星模型。A/B 指差分推断的较亮帧，? 表示方向不一致。R 越小表示正反幅度越接近。单帧亮点需要独立复查。</p><p><a href="Vetting.pdf">图册</a> · <a href="Screen.csv">全场</a> · <a href="Vetting.csv">候选</a> · <a href="Frames.csv">逐曝光</a> · <a href="Replay.csv">重放核验</a></p><table><tr><th>ID</th><th>亮帧</th><th>R</th><th>PSF 状态</th><th>复查标记</th></tr>'+''.join(links)+'</table>',encoding='utf8')
