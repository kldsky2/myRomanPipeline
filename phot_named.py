"""Ordered source selections and cache-only exposure reports."""
import csv
import re
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import AsinhNorm


def selection(ids,path):
    rows=[[i] for i in ids or []]
    if path:
        with path.open(encoding='utf-8-sig',newline='') as stream:
            rows=[[v.strip() for v in r] for r in csv.reader(stream) if r and r[0].strip() and not r[0].startswith('#')]
        if rows and rows[0] in (['source_id'],['source_id','alias']):rows.pop(0)
    result={}
    for row in rows:
        key=row[0].upper()
        if len(row)>2 or not re.fullmatch('(?:C[0-9]{6,}|S[0-9]{4,})',key):raise ValueError('Expected S0001 or C000001 IDs and optional alias')
        if key in result:raise ValueError('Duplicate source: '+key)
        alias=row[1] if len(row)>1 else ''
        if alias and not re.fullmatch(r'[A-Za-z0-9][ A-Za-z0-9_.+()-]{0,19}',alias):
            raise ValueError('Use short ASCII aliases starting with a letter or digit (max 20)')
        result[key]=alias
    if not result:raise ValueError('Empty source selection')
    return result


def choose(cat,requested):
    lookup=dict(zip(cat.rank_id,cat.source_id)) if 'rank_id' in cat else {}
    resolved={lookup.get(k,k):v for k,v in requested.items()}
    if len(resolved)!=len(requested):raise ValueError('Duplicate S and C identifiers for the same source')
    requested=resolved
    missing=set(requested)-set(cat.source_id)
    if missing:raise ValueError('Not in this catalog.csv: '+', '.join(sorted(missing)))
    cat=cat.set_index('source_id',verify_integrity=True).loc[list(requested)].reset_index()
    cat['alias']=list(requested.values())
    cat['display']=[f'{a} ({k})' if a else k for k,a in zip(cat.get('display',cat.source_id),cat.alias)]
    return cat


def limits(x):
    v=x[np.isfinite(x)]
    lo,hi=np.percentile(v,[1,99.8]) if v.size else (0,1)
    return AsinhNorm(max((hi-lo)/30,1e-10),vmin=lo,vmax=max(lo+1e-9,hi))


def image(ax,x,norm,res=False):
    ax.imshow(x,origin='lower',interpolation='nearest',norm=norm,cmap='RdBu_r' if res else 'gray')
    ax.set_facecolor('#9867aa');ax.set_xticks([]);ax.set_yticks([])


def figure(title,w=7.1,h=3.25):
    fig=Figure(figsize=(w,h),layout='constrained');fig.suptitle(title,fontsize=11)
    return fig


class Details:
    def __init__(self,cat):
        self.cat=cat
        self.stamps={};self.times={};self.fields={}

    def __call__(self,row,f,p,root):
        from phot_crowd import _uv
        from scipy.ndimage import map_coordinates
        with np.load(root/(Path(row.file).stem+'.npz')) as z:
            self.times[row.file]=str(z['start_time']) if 'start_time' in z else ''
        y,x=np.mgrid[-16:17,-16:17]
        sky=p[:,None,None,:]+np.stack((-x,y),axis=-1)*.04
        uv=_uv(f,sky.reshape(-1,2)).reshape(sky.shape)
        self.stamps[row.file]=map_coordinates(f.data,np.moveaxis(uv[...,::-1],-1,0),order=1,cval=np.nan)
        for i,(u,v) in enumerate(_uv(f,p)):
            score=(np.isfinite(self.stamps[row.file][i,16,16]),row.band=='F158',np.isfinite(self.stamps[row.file][i]).sum())
            if i not in self.fields or score>self.fields[i][0]:
                self.fields[i]=(score,row,f.data,u,v)

    def export(self,root,dest,stack,phot):
        from phot_atlas import _bookmarks
        raw=pd.read_csv(root/'crowdscope'/'photometry.csv',float_precision='round_trip')
        raw['time_start']=raw.file.map(self.times)
        bands=stack['bands'].tolist()
        with PdfPages(dest/'Selected.pdf') as book:
            for i,r in enumerate(self.cat.itertuples()):
                folder=dest/'sources'/r.source_id;folder.mkdir(parents=True)
                def emit(fig,key):
                    fig.savefig(folder/(key+'.pdf'));book.savefig(fig);fig.clear()
                d=raw[raw.source_id==r.source_id].sort_values(['band','time_start','file']).copy()
                d['frame']=[f'R{j:02d}' for j in range(1,len(d)+1)]
                t=phot[phot.source_id==r.source_id].copy();t['alias']=r.alias
                t['frame']=t.file.map(d.set_index('file').frame);t['time_start']=t.file.map(self.times)
                t.sort_values('frame').to_csv(folder/'Photometry.csv',index=False)
                _,row,field,u,v=self.fields[i]
                fig=figure(r.display+'   /   '+row.file);a,b=fig.subplots(1,2)
                image(a,field,limits(field));a.scatter(u,v,s=130,facecolors='none',edgecolors='#ffae24',lw=.8)
                a.set_title('Native fitted region',fontsize=9)
                stamp=self.stamps[row.file][i];image(b,stamp,limits(stamp));b.set_title('1.32 arcsec   /   N up, E left',fontsize=9)
                b.plot([2,8],[16,16],'w-',lw=.8);b.plot([16,16],[2,8],'w-',lw=.8)
                emit(fig,'Field')
                fig=figure(r.display+'   /   Registered stacks, 1.32 arcsec   /   N up, E left',max(3,1.18*len(bands)+.9),5)
                axes=fig.subplots(4,len(bands),squeeze=False)
                for j,k in enumerate(bands):
                    f,c,e=[stack[key][i,j] for key in ('field','clean','residual')]
                    norm=limits(f);a=abs(e[np.isfinite(e)]);mx=max(1e-9,np.percentile(a,99) if a.size else 1)
                    for q,(label,x) in enumerate(zip(['Field','Deblended','All stars','Residual'],[f,c,f-e,e])):
                        ax=axes[q,j];image(ax,x,AsinhNorm(mx/10,vmin=-mx,vmax=mx) if q==3 else norm,q==3)
                        if not j:ax.set_ylabel(label)
                        if not q:ax.set_title(k,fontsize=9)
                emit(fig,'MultiBand')
                with PdfPages(folder/'Exposure.pdf') as pages:
                    for start in range(0,len(d),12):
                        fig=figure(r.display+'   /   Single exposures, 1.32 arcsec   /   N up, E left',7.1,6.4)
                        axes=fig.subplots(3,4).ravel()
                        for ax in axes:ax.set_visible(False)
                        for ax,m in zip(axes,d.iloc[start:start+12].itertuples()):
                            ax.set_visible(True);image(ax,self.stamps[m.file][i],limits(stack['field'][i,bands.index(m.band)]))
                            ax.set_title(f'{m.frame}   {m.band}   {m.flag}\n{m.time_start[:19]}',fontsize=7)
                        pages.savefig(fig);book.savefig(fig);fig.clear()
                ok=d[(d.flag=='OK')&(d.err_njy>0)]
                fig=figure(r.display+'   /   Same-exposure PSF photometry');ax=fig.subplots()
                ix=dict(zip(d.file,range(len(d))))
                ax.errorbar(ok.file.map(ix),ok.flux_njy,yerr=ok.err_njy,fmt='ko',ms=4,capsize=1.7,label='CrowdScope')
                if 'strict' in t:
                    for origin,g in t[t.strict==True].groupby('origin'):
                        ax.errorbar(g.file.map(ix),g.psf_flux,yerr=g.psf_flux_err,fmt='s' if origin=='archive' else '^',
                                    color='#285b95' if origin=='archive' else '#b84b28',mfc='none',capsize=1.7,label=origin+' (strict)')
                step=max(1,int(np.ceil(len(d)/14)));ax.set_xticks(list(ix.values())[::step],d.frame.tolist()[::step]);ax.legend(frameon=False)
                ax.set(xlabel='Exposure (see Photometry.csv); missing pairs omitted',ylabel='PSF flux density (nJy)');emit(fig,'PSF')
                fig=figure(r.display+'   /   CrowdScope   /   Inverse-variance means, formal errors');ax=fig.subplots();records=[]
                for j,k in enumerate(bands):
                    g=ok[ok.band==k];val=err=np.nan
                    if len(g):
                        w=1/g.err_njy**2;val=np.average(g.flux_njy,weights=w);err=w.sum()**-.5
                        ax.errorbar(j,val,yerr=err,fmt='ko',capsize=2)
                    records.append([r.rank_id,r.source_id,r.alias,k,val,err,len(g),sum(d.band==k)])
                pd.DataFrame(records,columns='rank_id source_id alias band flux_njy err_njy usable total'.split()).to_csv(folder/'SED.csv',index=False)
                ax.set_xticks(range(len(bands)),[f'{k}\n{n}/{total}' for _,_,_,k,_,_,n,total in records]);ax.set(xlabel='Filter (usable / total)',ylabel='Flux density (nJy)');emit(fig,'SED')
                fig=figure(r.display+'   /   CrowdScope   /   Individual exposures',7.1,1.42*len(bands)+.75)
                from astropy.time import Time
                timed=bool(d.time_start.str.len().min())
                if timed:
                    times=Time(d.time_start.tolist()).mjd;start=np.floor(times.min());coord=dict(zip(d.file,times-start))
                else:coord=ix
                for ax,k in zip(fig.subplots(len(bands),1,squeeze=False,sharex=True).ravel(),bands):
                    g=ok[ok.band==k];ax.errorbar(g.file.map(coord),g.flux_njy,yerr=g.err_njy,fmt='ko',ms=3.8,capsize=1.7);ax.set_ylabel(k+' (nJy)')
                    if not len(g):ax.text(.5,.5,'No valid flux',transform=ax.transAxes,ha='center')
                ax.set_xlabel(f'Exposure start (MJD - {start:.0f})' if timed else 'Exposure index (zero based; times unavailable)')
                emit(fig,'Lightcurve')
            _bookmarks(book,self.cat.display.tolist(),1,stride=5+(len(d)+11)//12)
