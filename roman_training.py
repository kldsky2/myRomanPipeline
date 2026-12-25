"""Per-exposure training audit. The bright-only model is never promoted."""
import json
import numpy as np
import pandas as pd


def save_refs(out,path,lo,refs,ps,options):
    dest=out/'training'/path.stem
    dest.mkdir(parents=True)
    templates=refs.pop('templates',None)
    t=pd.DataFrame(refs); t.x+=lo[0];t.y+=lo[1]
    t.insert(0,'training_rank',np.arange(1,len(t)+1))
    t.to_csv(dest/'references.csv',index=False)
    result=dict(parameters=options,n=len(t),production='all selected stars',
                experiment='insufficient support' if options['bright_check'] else 'disabled')
    if templates is not None:
        np.savez(dest/'split.npz',general=templates[0],bright=templates[1])
        result['experiment']='internal holdout; fixed centroids; not independent exposure validation'
        for tag,mask in [('bright',t.bright),('other',~t.bright)]:
            s=t[t.held&mask]
            result[tag]=dict(n=len(s),general_median=float(s.general.median()),
                             bright_median=float(s.bright_only.median()),improved=int((s.bright_only<s.general).sum()))
    (dest/'metrics.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    if options.get('tables_only'):return
    from matplotlib.figure import Figure
    fig=Figure(figsize=(8,6),layout='constrained');a,b,c,d=fig.subplots(2,2).ravel()
    fig.suptitle(path.name,fontsize=9)
    im=a.scatter(t.x,t.y,c=np.log10(t.snr),s=7);fig.colorbar(im,ax=a,label='log10 peak S/N')
    a.set(xlabel='Detector x (pix)',ylabel='Detector y (pix)')
    h=b.hist2d(((t.dx+.5)%1)-.5,((t.dy+.5)%1)-.5,bins=4,range=[[-.5,.5],[-.5,.5]])
    fig.colorbar(h[-1],ax=b,label='Stars');b.set(xlabel='x phase',ylabel='y phase')
    c.scatter(t.snr,t.width,s=6);c.set(xscale='log',xlabel='Peak S/N',ylabel='Core moment radius (pix)')
    if templates is not None:
        d.scatter(t.snr,t.general,label='General',s=7);d.scatter(t.snr,t.bright_only,label='Bright only',s=7)
        d.set(xscale='log',xlabel='Held-out peak S/N',ylabel='Relative residual norm');d.legend(frameon=False)
    else:
        d.imshow(ps,origin='lower');d.set_title('Finite empirical PSF')
    fig.savefig(dest/'training.pdf');fig.savefig(dest/'training.png',dpi=300)
