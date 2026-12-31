"""Offline SFFT pair reports. No peak finding, fitting or catalog preselection."""
import json
import re
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree


def load(folder, override=None):
    run = json.loads((folder/'run.json').read_text())
    opt = run['settings']
    if opt['stage'] != 'detect':
        raise ValueError('--run/--reverse require detect directories, not build directories')
    src = Path(opt['run'])
    build = override or (src if src.is_absolute() else folder.parent/src)
    if not override and not src.is_absolute() and not (build/'run.json').is_file():
        options={d.resolve() for d in (folder.parent/src.name,src) if (d/'run.json').is_file()}
        if len(options)==1: build=options.pop()
    if not (build/'run.json').is_file():
        raise ValueError('Build not found. Specify --build or --reverse-build explicitly')
    meta = json.loads((build/'run.json').read_text())
    cfg = meta['settings']
    if cfg['method']!='sfft' or len(meta['refs'])!=1 or len(meta['epochs'])!=1:
        raise ValueError('Atlas requires one SFFT reference and one science exposure')
    ref, epoch = meta['refs'][0], meta['epochs'][0]
    a,b = [Path(r['path']).name for r in (ref,epoch)]
    tab = pd.read_csv(folder/'candidates.csv')
    forced = pd.read_csv(folder/'forced.csv')
    if len(forced)!=1 or len(tab)!=run['candidates'] or a==b:
        raise ValueError('Inconsistent detection tables')
    for table in (tab,forced):
        if not ((table.file==b)&(table.band==meta['band'])&(abs(table.mjd-epoch['mjd'])<1e-8)).all():
            raise ValueError('Exposure, filter or MJD mismatch')
    if Path(epoch['product']).name!=epoch['product']:
        raise ValueError('Expected local difference filename')
    with fits.open(build/epoch['product'],memmap=False) as hd:
        hdr=hd[0].header
        w=WCS(hdr)
        diff=np.where(hd['MASK'].data==0,hd[0].data,np.nan)
        sci=hd['SCI'].data.copy()
        psf=hd['PSF'].data.copy()
        if hdr['FILTER']!=meta['band'] or hdr['METHOD']!='sfft' or abs(hdr['MJD-OBS']-epoch['mjd'])>1e-8:
            raise ValueError('Wrong FITS metadata')
    refimage=fits.getdata(build/'reference.fits',memmap=False)
    size=cfg['size']; mid=size//2
    target=SkyCoord(cfg['ra'],cfg['dec'],unit='deg')
    if (any(im.shape!=(size,size) for im in (diff,sci,refimage)) or
            target.separation(w.pixel_to_world(mid,mid)).arcsec>1e-5 or
            not np.allclose(w.pixel_scale_matrix,np.diag([-1,1])*cfg['scale']/3600,atol=1e-12,rtol=0)):
        raise ValueError('Unexpected image grid')
    if len(tab):
        xy=tab[['x','y']].to_numpy(float)
        if (not np.isfinite(tab[['x','y','score','ra','dec','delta_njy']].to_numpy(float)).all()
                or not ((xy>=0)&(xy<size)&(xy==np.floor(xy))).all() or tab.duplicated(['x','y']).any()):
            raise ValueError('Invalid or duplicate peak coordinates')
        x,y=xy.astype(int).T
        if (not np.isfinite(diff[y,x]).all() or
                not (SkyCoord(tab.ra,tab.dec,unit='deg').separation(w.pixel_to_world(x,y)).arcsec<1e-4).all() or
                not (abs(tab.score)>=opt['threshold']-1e-10).all() or
                not (tab.sign==np.where(tab.score>0,'+','-')).all()):
            raise ValueError('Peak table does not match product')
    return dict(table=tab, center=target, grid=w, scale=cfg['scale'], band=meta['band'],
                ref=refimage,sci=sci,diff=diff,psf=psf,files=[a,b],times=[ref['mjd'],epoch['mjd']],
                threshold=opt['threshold'],half=cfg['half'],build=build,forced=forced.status.iloc[0])


def rank(ab,ba):
    a=ab['table']; b=ba['table'] if ba else a.iloc[:0]
    if ba:
        if (ab['files']!=ba['files'][::-1] or ab['band']!=ba['band'] or ab['times']!=ba['times'][::-1]
                or ab['threshold']!=ba['threshold'] or ab['half']!=ba['half'] or ab['scale']!=ba['scale']
                or ab['center'].separation(ba['center']).arcsec>1e-5
                or not np.allclose(ab['sci'],ba['ref'],equal_nan=True)
                or not np.allclose(ab['ref'],ba['sci'],equal_nan=True)):
            raise ValueError('Expected swapped exposures on identical grid with same threshold and kernel width')
    p=pair_rows(a,b)
    p['sep']=SkyCoord(p.ra.to_numpy(float),p.dec.to_numpy(float),unit='deg').separation(ab['center']).arcsec
    p['pair_arcsec']=np.hypot((p.ab_x-p.ba_x).astype(float),(p.ab_y-p.ba_y).astype(float))*ab['scale']
    p=p.sort_values('sep',kind='stable').reset_index(drop=True)
    p.insert(0,'id',[f'D{i+1:02d}' for i in range(len(p))])
    return p


def pair_rows(a,b):
    links={}
    if len(a) and len(b):
        # Deterministic tie break by original row, not by sign or score.
        def nearest(t,u):
            pts=u[['x','y']].to_numpy(float); tree=cKDTree(pts)
            return [min(tree.query_ball_point(q,1.),key=lambda j:(np.linalg.norm(pts[j]-q),j),default=None)
                    for q in t[['x','y']].to_numpy(float)]
        f,g=nearest(a,b),nearest(b,a)
        links={i:j for i,j in enumerate(f) if j is not None and g[j]==i}
    used=set(links.values())
    rows=[]
    for i,j in ([(i,links.get(i)) for i in range(len(a))]+[(None,j) for j in range(len(b)) if j not in used]):
        pos=a.iloc[i] if i is not None else b.iloc[j]
        row=dict(x=int(pos.x),y=int(pos.y),ra=pos.ra,dec=pos.dec,
                 match='AB only' if j is None else ('BA only' if i is None else 'paired'))
        for label,table,num in [('ab',a,i),('ba',b,j)]:
            row[label+'_row']=num+1 if num is not None else np.nan
            for key in ('x','y','ra','dec','score','delta_njy'):
                row[label+'_'+key]=table.iloc[num][key] if num is not None else np.nan
        rows.append(row)
    cols=['x','y','ra','dec','match']+[s+'_'+k for s in ('ab','ba') for k in ('row','x','y','ra','dec','score','delta_njy')]
    return pd.DataFrame(rows,columns=cols)


def annotate(p,catalogs,radius):
    # Static rank rows are associations only, not measurements in this exposure.
    q=SkyCoord(p.ra.to_numpy(float),p.dec.to_numpy(float),unit='deg')
    names=[]
    for spec in catalogs:
        name,sep,path=spec.partition('=')
        if not sep or not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',name) or name in names:
            raise ValueError('Use distinct --catalog NAME=Rank.csv labels')
        names.append(name)
        t=pd.read_csv(Path(path),dtype=str,keep_default_na=False)
        key=next((k for k in ('rank','source_id','id') if k in t and t[k].is_unique and t[k].str.strip().ne('').all()),None)
        if not key or not {'ra','dec'}<=set(t):
            raise ValueError('Expected one row per object: unique rank/source_id/id, ra, dec in degrees')
        coords=t[['ra','dec']].to_numpy(float)
        if not np.isfinite(coords).all():raise ValueError('Invalid catalog position')
        src=SkyCoord(coords[:,0],coords[:,1],unit='deg')
        ambiguous=t.get('ambiguous',pd.Series(False,index=t.index)).astype(str).str.lower().isin(['1','true','yes']).to_numpy()
        hits=[]
        for pos in q:
            d=pos.separation(src).arcsec
            ix=np.flatnonzero(d<=radius)
            ix=ix[np.argsort(d[ix])]
            hits.append(('NO_MATCH_IN_TABLE' if not len(ix) else 'MULTIPLE' if len(ix)>1 else 'AMBIGUOUS' if ambiguous[ix[0]] else 'NEARBY',
                         '|'.join(t[key].iloc[ix]),d[ix[0]] if len(ix) else np.nan))
        for j,col in enumerate(('state','ids','sep_arcsec')):p[name+'_'+col]=[r[j] for r in hits]
    return names


def render(out,p,ab,ba,radius):
    import matplotlib as mpl
    (out/'pages').mkdir()
    with mpl.rc_context({'font.family':'STIXGeneral','font.size':9,'axes.linewidth':.7,
                         'pdf.fonttype':42,'mathtext.fontset':'stix','xtick.direction':'in',
                         'ytick.direction':'in','xtick.top':True,'ytick.right':True}):
        from matplotlib import pyplot as plt, patheffects as pe
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.colors import AsinhNorm, Normalize
        from matplotlib.patches import Circle
        w = ab['grid']
        scale = ab['scale']
        N = len(ab['diff'])
        mid = N // 2
        band = ab['band']
        times = ab['times']
        ims = [ab['ref'], ab['sci'], ab['diff'], ba['diff'] if ba else np.full_like(ab['diff'], np.nan)]
        hi = float('%.2g' % max(1, np.nanpercentile(np.abs(ims[:2]), 99.7)))
        lim = float('%.2g' % max(1, np.nanpercentile(np.abs(ims[2:]), 99)))
        barlen = float('%.1g' % (scale * 4.5))
        npages = 1 + (len(p) + 2) // 3
        cm = [plt.get_cmap('gray').with_extremes(bad='#a4acae'), plt.get_cmap('RdBu_r').with_extremes(bad='#a4acae')]
        norm = [AsinhNorm(linear_width=hi / 40, vmin=-hi / 40, vmax=hi), Normalize(-lim, lim)]

        def image(ax, i):
            ax.set_facecolor('#e9e5d9')
            return ax.imshow(ims[i], origin='lower', interpolation='nearest', norm=norm[i // 2], cmap=cm[i // 2])

        def bar(fig, im, box, ticks, label):
            cb = fig.colorbar(im, cax=fig.add_axes(box), orientation='horizontal', ticks=ticks)
            cb.set_ticklabels([format(v, '.3g') for v in ticks])
            cb.set_label(label, labelpad=1)
            cb.ax.minorticks_off()
            cb.ax.tick_params(labelsize=8, length=2, pad=2)

        def score(s):
            return f'{s:+.2f}' if np.isfinite(s) else 'not listed'
        fx = [pe.withStroke(linewidth=1.5, foreground='black')]
        with PdfPages(out / 'Atlas.pdf') as pdf:
            fig = plt.figure(figsize=(7.1, 8.4))
            ax = fig.add_axes([0.123, 0.164, 0.825, 0.6973], projection=w)
            im = image(ax, 2)
            ax.coords[0].set_major_formatter('hh:mm:ss.s')
            ax.coords[1].set_major_formatter('dd:mm:ss')
            ax.coords[0].set_axislabel('Right ascension (ICRS)')
            ax.coords[1].set_axislabel('Declination (ICRS)')
            ax.tick_params(direction='in')
            ax.set(xlim=(-0.5, N - 0.5), ylim=(-0.5, N - 0.5))
            fig.savefig(out / 'Unmarked.png', dpi=300)
            ax.plot(mid, mid, '+', ms=11, color='#ffed37', mew=1.4, path_effects=fx)
            fig.text(0.535, 0.952, f'{band}   /   SFFT difference peaks   /   {len(p)} positions', ha='center', size=14)
            fig.text(0.535, 0.915, 'AB difference     |     Yellow cross: search center     |     North up, east left', ha='center')
            fig.text(0.535, 0.887, 'Circles: paired     /     Squares: AB only     /     Triangles: BA only     /     Gray: masked', ha='center')
            if radius:
                ax.add_patch(Circle((mid, mid), radius / scale, fill=False, ls='--', lw=0.7, color='#278c78'))
            pts = p[['x', 'y']].values
            labels = []
            for r in p.itertuples():
                x, y = (r.x, r.y)
                ax.plot(x, y, {'paired': 'o', 'AB only': 's', 'BA only': '^'}[r.match], ms=7, mfc='none', mec='black', mew=0.85)
                if len(p) > 80:
                    continue

                def cost(u, v):
                    return min([np.hypot((u - i) * 0.68, v - j) for i, j in pts] + [np.hypot((u - i) * 0.54, v - j) for i, j in labels] + [np.hypot(u - mid, v - mid), u - 1, N - 2 - u, v, N - 1 - v])
                opts = [(x + rad * np.cos(t), y + rad * np.sin(t)) for rad in np.array([4.5, 6, 8]) * N / 129 for t in np.arange(0, 6.28, np.pi / 8)]
                u, v = max(opts, key=lambda q: min(cost(*q), 4.5) - 0.15 * np.hypot(q[0] - x, q[1] - y))
                labels.append((u, v))
                ax.annotate(r.id[1:], (x, y), (u, v), ha='center', va='center', fontsize=8, color='black', bbox=dict(fc='white', ec='none', pad=0.3, alpha=0.87), arrowprops=dict(arrowstyle='-', lw=0.5, shrinkB=4))
            bar(fig, im, [0.245, 0.077, 0.58, 0.012], [-lim, -lim / 2, 0, lim / 2, lim], 'AB difference (nJy per pixel)')
            fig.text(0.53, 0.014, 'IDs follow the distance ranking. Positions are residual peaks, not confirmed variables.', ha='center')
            pdf.savefig(fig, dpi=300)
            fig.savefig(out / 'Map.png', dpi=300)
            plt.close(fig)
            for j in range(0, len(p), 3):
                height=8.0-2.008*(3-len(p.iloc[j:j+3]))
                fig = plt.figure(figsize=(7.1, height))
                fig.text(0.045, 0.965, f'{band}    |    A: MJD {times[0]:.6f}     B: MJD {times[1]:.6f}  UTC', size=11)
                fig.text(0.95, 0.965, f'SFFT    {j // 3 + 2} / {npages}', ha='right')
                fig.text(0.045, 0.932, 'A and B: registered exposures.   AB: B minus matched A.   BA: A minus matched B.   North up, east left.')
                for i, title in enumerate(['Exposure A', 'Exposure B', 'AB difference', 'BA difference' if ba else 'BA not supplied']):
                    fig.text(0.156 + i * 0.23, 0.893, title, size=10, ha='center')
                for n, r in enumerate(p.iloc[j:j + 3].itertuples()):
                    bottom = 0.654 - n * 0.251
                    x, y = (r.x, r.y)
                    fig.text(0.046, bottom + 0.211, f'{r.id}     {r.sep:.3f}″     {r.ra:.7f}°,  {r.dec:.7f}°', size=9.4)
                    fig.text(0.955, bottom + 0.211, f'Score     AB  {score(r.ab_score)}     /     BA  {score(r.ba_score)}', ha='right')
                    panels = []
                    for i in range(4):
                        ax = fig.add_axes([0.046 + i * 0.23, bottom, 0.22, 0.19525])
                        panels.append(image(ax, i))
                        ax.set(xlim=(x - 12.5, x + 12.5), ylim=(y - 12.5, y + 12.5), xticks=[], yticks=[])
                        if not ba and i == 3:
                            ax.set_visible(False)
                            continue
                        if 1.5 < np.hypot(x-mid,y-mid) and abs(x-mid)<12 and abs(y-mid)<12:
                            ax.plot(mid, mid, '+', color='#ffed37', ms=7, path_effects=fx)
                        for dx, dy in [(-1, 0), (0, -1)]:
                            ax.plot([x + dx * 5, x + dx * 2], [y + dy * 5, y + dy * 2], color='#39ffcd', lw=1.05, path_effects=fx)
                        if i == 3 and np.isfinite(r.ba_x) and (r.ba_x != x or r.ba_y != y):
                            ax.plot(r.ba_x, r.ba_y, 'o', mfc='none', mec='k', ms=5, mew=0.7)
                        if i == 0:
                            ax.plot([x - 11, x - 11 + barlen / scale], [y - 10.7] * 2, color='white', lw=1.3, path_effects=fx)
                bar(fig, panels[0], [0.055, 0.121, 0.416, 0.01], [0, hi / 10, hi], 'A, B  (nJy per pixel; asinh)')
                bar(fig, panels[2], [0.53, 0.121, 0.416, 0.01], [-lim, -lim / 2, 0, lim / 2, lim], 'Difference  (nJy per pixel)')
                fig.text(0.046, 0.054, f'Mint ticks: peak.   Yellow cross: search center.   Ring: offset BA peak.   White bar: {barlen:g}″.   Stamp: {25 * scale:g}″ wide.')
                fig.text(0.046, 0.025, 'Gray: masked.   Beige: outside image.   Not listed: no matched catalog peak.   Scores are not Gaussian significances.')
                # Collapse unused rows on the final page without changing stamp sizes.
                if height<8:
                    def adjust(y):
                        return 1-(1-y)*8/height if y>.15 else y*8/height
                    for artist in fig.texts:
                        px,py=artist.get_position()
                        artist.set_position((px,adjust(py)))
                    for axis in fig.axes:
                        px,py,width,hh=axis.get_position(original=True).bounds
                        axis.set_position([px,adjust(py),width,hh*8/height])
                pdf.savefig(fig, dpi=300)
                fig.savefig(out / 'pages' / f'page_{j // 3 + 2:02}.png', dpi=300)
                plt.close(fig)


def report(a,out,forward,reverse):
    ab=load(forward,a.build)
    ba=load(reverse,a.reverse_build) if reverse else None
    p=rank(ab,ba)
    total=len(p)
    if a.search_radius is not None:
        p=p.loc[p.sep<=a.search_radius].copy()
    names=annotate(p,a.catalog,a.match_radius)
    p['page']=np.arange(len(p))//3+2
    p['row_on_page']=np.arange(len(p))%3+1
    p.insert(1,'sep_arcsec',p.sep)
    p.insert(2,'band',ab['band'])
    p['sign_reversed']=np.where(p.match=='paired',np.where(p.ab_score*p.ba_score<0,'YES','NO'),'NA')
    p['static_check']='NOT_REQUESTED'
    if names:
        states=p[[name+'_state' for name in names]]
        p['static_check']=np.where(states.eq('NO_MATCH_IN_TABLE').all(axis=1),'NO_MATCH_IN_TABLES',
            np.where(states.isin(['MULTIPLE','AMBIGUOUS']).any(axis=1),'AMBIGUOUS','NEARBY'))
    p.drop(columns='sep').to_csv(out/'Rank.csv',index=False,float_format='%.10f')
    render(out,p,ab,ba,a.search_radius)
    counts={s:int((p.match==s).sum()) for s in ('paired','AB only','BA only')}
    print(f"{ab['band']}  {len(p)}/{total} peak positions  |  {counts}")
    if len(p):print(p[['id','sep','match','ab_score','ba_score','page']].head(5).round(3).to_string(index=False,na_rep='--'))
    print('Center only:',ab['forced'],ba['forced'] if ba else '', '| Open index.html or Atlas.pdf; full list: Rank.csv')
    links=p[['id','page','sep_arcsec','ra','dec','match','ab_score','ba_score','static_check']+
            [n+'_'+k for n in names for k in ('state','ids','sep_arcsec')]].copy()
    links['page']=[(out/'pages'/f'page_{i:02}.png').relative_to(out).as_posix() for i in p.page]
    page=links.round({'sep_arcsec':4,'ab_score':2,'ba_score':2,'ra':8,'dec':8}).to_html(index=False,na_rep='--',border=0)
    for path in links.page.unique():
        page=page.replace('<td>'+path+'</td>',f'<td><a href="{path}">Stamps</a></td>')
    text=(f'<meta charset="utf-8"><title>SFFT peak atlas</title><style>body{{font:16px system-ui;margin:3%}}'
          'td,th{padding:.45em;text-align:right;border-bottom:1px solid #ddd}tr:hover{background:#edf6fa}</style>'
          f'<h2>{escape(ab["band"])} | {len(p)} of {total} SFFT peak positions</h2>'
          '<a href="Atlas.pdf">Atlas PDF</a> · <a href="Rank.csv">CSV</a> · <a href="Unmarked.png">Unmarked field</a>'
          f'<p>Search center (ICRS): {ab["center"].ra.deg:.8f}, {ab["center"].dec.deg:.8f} deg. '
          f'Radius: {a.search_radius or "full field"} (arcsec). Dashed circle, if shown, is a selection, not a confidence region.</p>'
          f'<p>A: {escape(ab["files"][0])}<br>B: {escape(ab["files"][1])}</p>'
          '<p>Peaks are not confirmed variables. Gray pixels are masked. Scores are empirical. '
          'AB and BA are not independent. Missing matches do not establish absence. Coordinates use AB when available.</p>'
          '<a href="Map.png"><img width="450" src="Map.png" alt="Field map"></a>')
    (out/'index.html').write_text(text+page,encoding='utf8')
    return dict(status='EXPLORATORY',settings=vars(a),band=ab['band'],files=ab['files'],mjd=ab['times'],
                static_check={k:int(v) for k,v in p.static_check.value_counts().items()},
                direction='bidirectional' if ba else 'forward',
                ra=ab['center'].ra.deg,dec=ab['center'].dec.deg,threshold=ab['threshold'],
                center_status=[v['forced'] for v in [ab,ba] if v],before_radius=total,selected=len(p),
                counts=counts,paired_opposite=int(((p.ab_score*p.ba_score)<0).sum()),match_pixels=1,
                input_rows=[len(v['table']) for v in [ab,ba] if v],catalogs=names,
                outputs=['index.html','Atlas.pdf','Rank.csv','Map.png','Unmarked.png','pages/'])


def search_pair(a,out,subtract,detect):
    from argparse import Namespace
    folders=[]
    for label,(ref,sci) in [('AB',a.pair),('BA',a.pair[::-1])]:
        build=out/label; result=out/(label+'_detect')
        build.mkdir();result.mkdir()
        cfg=Namespace(stage='build',ra=a.ra,dec=a.dec,refs=[ref],epochs=[sci],size=a.size,
                      scale=a.scale,method='sfft',half=a.half,epoch_psfs=None,fwhm=a.fwhm,
                      ref_fwhm=None,ref_psf=None,fits_conversion=None,out=Path(label))
        print('SFFT',label,flush=True)
        meta=subtract(cfg,build)
        (build/'run.json').write_text(json.dumps(meta,default=str,indent=2,allow_nan=False))
        opt=Namespace(stage='detect',run=build,threshold=a.threshold,partial_forced=a.partial_forced,
                      crowd=None,radius=.12,out=Path(result.name))
        record=detect(opt,result)
        record['settings']['run']=label
        (result/'run.json').write_text(json.dumps(record,default=str,indent=2,allow_nan=False))
        folders.append(result)
    return report(a,out,*folders)
