"""Blind local SFFT pair search on overlapping sections of one ICRS grid."""
from itertools import product

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import NoConvergence, WCS
from scipy.ndimage import maximum_filter, minimum_filter

from dia_atlas import annotate, pair_rows
from roman_dia import flux_map, prepare, psf, resample, sfft


def grid(frames, scale):
    # Sample every native edge pixel, not just corners or RA/Dec extrema.
    _, data, _, native, *_ = frames[0]
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = native.pixel_to_world_values(*((np.array(data.shape[::-1])-1)/2))
    w.wcs.crpix = [1, 1]
    w.wcs.cdelt = np.array([-1, 1])*scale/3600
    bounds = []
    for _, image, _, transform, *_ in frames:
        ny, nx = image.shape
        x, y = np.arange(nx), np.arange(ny)
        sky = transform.pixel_to_world_values(np.r_[x,x,y*0,y*0+nx-1], np.r_[x*0,x*0+ny-1,y,y])
        xy = np.asarray(w.world_to_pixel_values(*sky))
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite footprint on common TAN grid')
        bounds.append((xy.min(axis=1), xy.max(axis=1)))
    lo, hi = np.max(np.array(bounds)[:,0], axis=0), np.min(np.array(bounds)[:,1], axis=0)
    if np.any(hi < lo):
        return w, None
    w.wcs.crpix = 1-np.floor(lo)
    shape = tuple((np.ceil(hi)-np.floor(lo)+1).astype(int)[::-1])
    if int(shape[0])*int(shape[1]) > 100_000_000:
        raise ValueError('Coverage exceeds 100 million grid pixels; increase --scale')
    return w, shape


def starts(length, size, stride):
    if length <= size:
        return [(length-size)//2]
    return np.linspace(0, length-size, 1+int(np.ceil((length-size)/stride))).round().astype(int)


def unique(rows):
    # Prefer a peak away from the tile boundary, then the larger absolute score.
    kept, seen = [], set()
    for r in sorted(rows, key=lambda v: (-v['margin'], -abs(v['score']), v['tile'])):
        x, y, s = r['x'], r['y'], r['sign']
        if any((x+i,y+j,s) in seen for i,j in product(range(-1,2),repeat=2)):
            continue
        seen.add((x,y,s))
        kept.append(r)
    return kept


def scan(a, w, frames, k, coverage, x0, y0, tile, peaks):
    rec = dict(tile=tile,x0=x0,y0=y0,common=0,AB='SKIP',BA='SKIP',reason='')
    y,x = np.indices((a.size,a.size))
    x += x0
    y += y0
    try:
        sky = w.pixel_to_world_values(x,y)
        images = [resample(frame,sky)[0] for frame in frames]
    except (ValueError, RuntimeError, NoConvergence) as exc:
        rec['reason'] = str(exc)
        return rec
    good = np.isfinite(images[0]) & np.isfinite(images[1])
    rec['common'] = int(good.sum())
    if rec['common'] < 256:
        rec['reason'] = 'Insufficient common clean pixels'
        return rec
    valid = minimum_filter(good, size=2*a.half+1, mode='constant', cval=0)
    inputs = [np.where(good,img,0.) for img in images]
    diffs = [np.full_like(images[0],np.nan) for _ in range(2)]
    hits = []
    for i, label in enumerate(('AB','BA')):
        try:
            d, _ = sfft(inputs[i],inputs[1-i],valid,a.half)
            d[~valid] = np.nan
            flux, noise = flux_map(d,k)
        except (MemoryError, ImportError, OSError):
            raise
        except Exception as exc:  # Isolate upstream solver failures; never switch methods.
            rec[label] = 'FAILED'
            rec[label+'_error'] = f'{type(exc).__name__}: {exc}'
            continue
        diffs[i] = d
        score = flux/noise
        ok = np.isfinite(score) & (x>=0) & (y>=0) & (x<coverage.shape[1]) & (y<coverage.shape[0])
        # Avoid truncated 5x5 peak neighborhoods at interior tile seams.
        edge = a.half+len(k)//2+2
        interior = ((x0<=0) | (x>=x0+edge)) & ((x0+a.size>=coverage.shape[1]) | (x<x0+a.size-edge))
        interior &= ((y0<=0) | (y>=y0+edge)) & ((y0+a.size>=coverage.shape[0]) | (y<y0+a.size-edge))
        strength = np.where(ok,abs(score),0.)
        ok &= interior
        coverage[y[ok],x[ok]] |= 1 << i
        rec[label] = 'OK'
        rec[label+'_pixels'] = int(ok.sum())
        rec[label+'_scatter_njy'] = noise
        mask = ok & (strength>=a.threshold) & (strength==maximum_filter(strength,size=5))
        rec[label+'_peaks'] = int(mask.sum())
        for v,u in zip(*np.where(mask)):
            ra,dec = sky[0][v,u],sky[1][v,u]
            row = dict(tile=tile,x=x[v,u],y=y[v,u],ra=ra,dec=dec,score=score[v,u],
                       sign='+' if score[v,u]>0 else '-',delta_njy=flux[v,u],
                       margin=min(u,v,a.size-1-u,a.size-1-v))
            hits.append((label,row,v,u))
    if hits:
        panels = np.pad(np.stack(images+diffs),((0,0),(13,13),(13,13)),constant_values=np.nan)
        for label,row,v,u in hits:
            row['stamp'] = panels[:,v:v+27,u:u+27].astype('f4')
            peaks[label].append(row)
    return rec


def catalog(out, peaks, a, band):
    tables = []
    for label in ('AB','BA'):
        peaks[label] = unique(peaks[label])
        table = pd.DataFrame(peaks[label],columns=['tile','x','y','ra','dec','delta_njy','score','sign','margin'])
        table.to_csv(out/f'{label}.csv',index=False)
        tables.append(table)
    p = pair_rows(*tables)
    for label, table in zip(('ab','ba'),tables):
        p[label+'_tile'] = (p[label+'_row']-1).map(table.tile).astype('Int64')
    p['band'] = band
    p['sign_reversed'] = np.where(p.match=='paired',np.where(p.ab_score*p.ba_score<0,'YES','NO'),'NA')
    p['max_abs_score'] = p[['ab_score','ba_score']].astype(float).abs().max(axis=1)
    p = p.sort_values(['max_abs_score','y','x'],ascending=[False,True,True],kind='stable').reset_index(drop=True)
    p.insert(0,'id',[f'D{i+1:05d}' for i in range(len(p))])
    p['page'] = np.arange(len(p))//4+2
    annotate(p,a.catalog,a.match_radius)
    p.to_csv(out/'Rank.csv',index=False)
    return p


def aligned_reverse(stamp, dx, dy):
    # One spare pixel on each side covers the mutual-neighbor match radius.
    return stamp[1-dy:26-dy, 1-dx:26-dx]


def atlas(out, p, peaks, coverage, status):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap
    with PdfPages(out/'Atlas.pdf') as pdf:
        fig = Figure(figsize=(8,8),layout='constrained')
        ax = fig.subplots()
        ax.imshow(coverage,origin='lower',interpolation='nearest',vmin=0,vmax=3,
                  cmap=ListedColormap(['#333333','#e99645','#559bcc','#eeeeee']))
        ax.scatter(p.x,p.y,facecolors='none',edgecolors='crimson',s=22)
        ax.set(xlabel='Grid x (pixel)',ylabel='Grid y (pixel)',title=f'{status} | {len(p)} positions | orange AB, blue BA, white both, dark unsearched')
        fig.savefig(out/'Map.png',dpi=150)
        pdf.savefig(fig)
        for start in range(0,len(p),4):
            fig = Figure(figsize=(9,10),layout='constrained')
            fig.suptitle('SFFT | North up, east left | gray: masked or unavailable | empirical scores')
            for j,r in enumerate(p.iloc[start:start+4].itertuples()):
                ab = peaks['AB'][int(r.ab_row)-1]['stamp'] if pd.notna(r.ab_row) else None
                ba = peaks['BA'][int(r.ba_row)-1]['stamp'] if pd.notna(r.ba_row) else None
                panels = (ab if ab is not None else ba)[:,1:-1,1:-1].copy()
                dx = dy = 0
                if ba is not None and ab is not None:
                    dx, dy = int(r.ba_x-r.x), int(r.ba_y-r.y)
                    panels[3] = aligned_reverse(ba[3], dx, dy)
                low, high = np.nanpercentile(panels[:2], [1, 99.8])
                lim = np.nanpercentile(abs(panels[2:]),99)
                for i,title in enumerate(('A','B',f'AB {r.ab_score:+.2f}',f'BA {r.ba_score:+.2f}')):
                    ax = fig.add_subplot(4,4,4*j+i+1)
                    opts = dict(cmap='RdBu_r',vmin=-lim,vmax=lim) if i>=2 else dict(cmap='gray',vmin=low,vmax=high)
                    ax.imshow(panels[i],origin='lower',interpolation='nearest',**opts)
                    ax.set(facecolor='0.5',xticks=[],yticks=[],title=title.replace('+nan','--'))
                    ax.plot([12,7],[7,12],marker='.',ls='none',color='lime')
                    if i == 3 and (dx or dy):
                        ax.plot(12+dx,12+dy,'o',mfc='none',mec='black',ms=6,mew=.7)
                    if i==0: ax.set_xlabel(f'{r.id}\n{r.ra:.7f}, {r.dec:.7f}',fontsize=9)
            pdf.savefig(fig,dpi=150)
    links = p[['id','page','ra','dec','ab_score','ba_score','ab_delta_njy','ba_delta_njy']].copy()
    links['page'] = [f'<a href="Atlas.pdf#page={n}">{n}</a>' for n in links.page]
    (out/'index.html').write_text(f'<meta charset="utf-8"><h2>{status}: {len(p)} SFFT positions</h2>'
        '<a href="Atlas.pdf">Atlas</a> | <a href="Rank.csv">Rank</a> | <a href="tiles.csv">Tile log</a>'
        '<p>Empirical scores, not significances. AB and BA are not independent.</p><img width="600" src="Map.png">'
        +links.to_html(index=False,escape=False,na_rep='--'),encoding='utf8')


def search_full(a,out):
    left,right = a.pair
    if left.samefile(right) or left.name==right.name:
        raise ValueError('Pair requires distinct exposures and basenames')
    frames = [prepare(path,a.scale,None) for path in a.pair]
    band = frames[0][4]
    if band != frames[1][4]: raise ValueError('Filter mismatch')
    k = psf(None,a.fwhm)
    halo = max(12,a.half+len(k)//2+2)
    stride = a.size-2*halo
    w,shape = grid(frames,a.scale)
    if shape is None:
        reason = 'No common WCS footprint'
        pd.DataFrame([dict(tile=0,common=0,AB='SKIP',BA='SKIP',reason=reason)]).to_csv(out/'tiles.csv',index=False)
        print(reason)
        return dict(status='FAILED',reason=reason,settings=vars(a),tiles=0,selected=0)
    coverage = np.zeros(shape,dtype='u1')
    peaks = {'AB':[], 'BA':[]}
    tiles = []
    for y,x in product(*(starts(n,a.size,stride) for n in shape)):
        tiles.append(scan(a,w,frames,k,coverage,x,y,len(tiles)+1,peaks))
    log = pd.DataFrame(tiles)
    log.to_csv(out/'tiles.csv',index=False)
    h = w.to_header()
    h['BIT0'] = 'AB searched'
    h['BIT1'] = 'BA searched'
    fits.writeto(out/'coverage.fits',coverage,h)
    counts = np.bincount(coverage.ravel(),minlength=4).tolist()
    incomplete = int((log[['AB','BA']]!='OK').any(axis=1).sum())
    status = 'FAILED' if not sum(counts[1:]) else ('PARTIAL' if incomplete else 'EXPLORATORY')
    raw = {label:len(rows) for label,rows in peaks.items()}
    p = catalog(out,peaks,a,band)
    atlas(out,p,peaks,coverage,status)
    print(f'{len(p)} positions; {incomplete}/{len(log)} incomplete tiles; {counts[3]} pixels searched both ways')
    return dict(status=status,settings=vars(a),method='sfft',direction='bidirectional',band=band,
                mjd=[f[6] for f in frames],factor_njy=[f[7] for f in frames],tiles=len(log),
                incomplete_tiles=incomplete,min_overlap=2*halo,raw_peaks=raw,selected=len(p),
                unique_peaks={label:len(rows) for label,rows in peaks.items()},
                coverage_pixels=dict(zip(('neither','AB_only','BA_only','both'),counts)))
