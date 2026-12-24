#!/usr/bin/env python3
"""Preview full Roman WFI L2 images covering an ICRS position.

This display tool bins valid native pixel centers onto a common TAN grid,
subtracts each frame's median and combines frames by valid pixel count.
It does not run the official romancal MosaicPipeline or retrieve L3 coadds.
Use wfi_stage1.py for Drizzle and optional L3 comparisons. Do not use this
preview for calibrated photometry.
"""
import numpy as np


def _wfi_grid(w, shape, ra, dec, scale):
    from astropy.wcs import WCS

    tan = WCS(naxis=2)
    tan.wcs.crpix = [1, 1]
    tan.wcs.crval = [ra, dec]
    tan.wcs.cdelt = [-scale / 3600, scale / 3600]
    tan.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    ny, nx = shape
    xs, ys = [np.r_[0:n-1:32, n-1] for n in (nx, ny)]
    x, y = np.meshgrid(xs, ys)
    u, v = tan.all_world2pix(*w(x, y), 0)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError('Invalid GWCS or outside TAN hemisphere')
    # Bilinear interpolation stays inside the extrema of the knot grid.
    lo, hi = zip(*[(int(np.floor(t.min()+0.5)), int(np.floor(t.max()+0.5))) for t in (u, v)])
    width, height = [b-a+1 for a, b in zip(lo, hi)]
    if width * height > 40_000_000:
        raise ValueError('Excessive single-frame TAN footprint; check center and scale')
    return lo, (height, width), xs, ys, u, v


def _wfi_strips(grid, nx):
    (ix, iy), (_, width), xs, ys, u, v = grid
    x = np.arange(nx)
    # Interpolate projected coordinates only, never the science values.
    rows = [np.array([np.interp(x, xs, r) for r in t]) for t in (u, v)]
    for j, (a, b) in enumerate(zip(ys[:-1], ys[1:])):
        stop = b + int(j == len(ys)-2)
        f = (np.arange(stop-a) / (b-a))[:, None]
        i, k = [np.floor(r[j] + f*(r[j+1]-r[j]) + 0.5).astype(np.int64) - origin
                for r, origin in zip(rows, (ix, iy))]
        yield slice(a, stop), k*width + i


def _wfi_project(dm, name, ra, dec, scale):
    from astropy import units as units_wfi
    from roman_datamodels.dqflags import pixel

    m = dm.meta
    ins, exp = m.instrument, m.exposure
    band, detector = str(ins.optical_element), str(ins.detector)
    seconds = float(exp.effective_exposure_time)
    if not (m.filename == name and str(m.product_type).lower() == 'l2' and
            type(dm).__name__ == m.model_type == 'ImageModel' and ins.name == 'WFI' and
            exp.type == 'WFI_IMAGE' and name.endswith(f'_{detector.lower()}_{band.lower()}_cal.asdf') and
            np.isfinite(seconds) and seconds > 0):
        raise ValueError('Invalid WFI L2 image identity or exposure')
    flux = str(m.cal_step.get('flux'))
    unit = {'INCOMPLETE': units_wfi.DN / units_wfi.s, 'COMPLETE': units_wfi.MJy / units_wfi.sr}.get(flux)
    labels = [m.get('bunit_data'), m.get('bunit_err'), getattr(dm.data, 'unit', None), getattr(dm.err, 'unit', None)]
    if unit is None or any(units_wfi.Unit(str(l)) != unit for l in labels if l is not None):
        raise ValueError('Unknown or inconsistent WFI units')
    data, err, dq = map(np.asarray, (dm.data, dm.err, dm.dq))
    dq2 = getattr(dm, 'dq2', None)
    flags = [dq] if dq2 is None else [dq, np.asarray(dq2)]
    ny, nx = data.shape
    if (min(nx, ny) < 2 or any(p.shape != data.shape for p in [err, *flags]) or
            any(p.dtype.kind != 'u' for p in flags) or data.dtype.kind != 'f' or err.dtype.kind != 'f'):
        raise ValueError('Invalid WFI planes')
    grid = _wfi_grid(m.wcs, data.shape, ra, dec, scale)
    good = np.isfinite(data)
    good &= np.isfinite(err)
    good &= err > 0
    for p in flags:
        good &= p == 0
    n = int(good.sum())
    if not n:
        raise ValueError('No valid native pixels')
    background = float(np.median(data[good], overwrite_input=True))
    (ix, iy), shape = grid[:2]
    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.float32)
    sat = gw = 0
    for sl, ids in _wfi_strips(grid, nx):
        sat += int(np.count_nonzero(dq[sl] & pixel.SATURATED.value))
        gw += int(np.count_nonzero(dq[sl] & pixel.GW_AFFECTED_DATA.value))
        keep = good[sl]
        ids = ids[keep]
        if not ids.size:
            continue
        # Limit bincount work space to the current projected strip.
        start = int(ids.min())
        ids -= start
        hist = np.bincount(ids)
        region = slice(start, start+hist.size)
        counts.ravel()[region] += hist
        sums.ravel()[region] += np.bincount(ids, weights=data[sl][keep])
    covered = counts > 0
    np.divide(sums, counts, out=sums, where=covered)
    np.subtract(sums, background, out=sums, where=covered)
    img = sums.astype(np.float32)
    if not np.isfinite(img).all():
        raise ValueError('Nonfinite projected intensity')
    meta = dict(filename=name, band=band, detector=detector, unit=str(unit), seconds=seconds,
                flux_step=flux, background=background, nx=nx, ny=ny, valid=n, saturated=sat,
                gw=gw, dq2_present=dq2 is not None, dq2_bad=int(np.count_nonzero(flags[1])) if dq2 is not None else None,
                weight_basis='valid_native_pixel_count', engineering=str(exp.get('engineering_quality')),
                problem=str(exp.get('data_problem')), assign_wcs=str(m.cal_step.get('assign_wcs')))
    return ix, iy, img, counts, meta


def project_frame(source, remote, ra, dec, scale):
    """Forward-bin a WFI L2 frame for display. Stack as sum(img*weight)/sum(weight).

    Array [0,0] is signed zero-based TAN (ix,iy); rows increase northward.
    Weights count accepted native centers, not inverse variance or exposure.
    """
    import re
    from contextlib import ExitStack
    from pathlib import Path
    import roman_datamodels as rdm

    ra, dec, scale = map(float, (ra, dec, scale))
    if not (0 <= ra < 360 and -90 <= dec <= 90 and np.isfinite(scale) and scale > 0):
        raise ValueError('Invalid TAN center or scale')
    if not isinstance(remote, bool) or not isinstance(source, str) or (not remote and not Path(source).is_absolute()):
        raise ValueError('Expected bool remote and product name or absolute local path')
    name = source if remote else Path(source).name
    if not re.fullmatch(r'r[0-9]{19}_[0-9]{4}_wfi(?:0[1-9]|1[0-8])_f[0-9]{3}[a-z]?_cal\.asdf', name):
        raise ValueError('Expected exact WFI imaging cal.asdf name')
    with ExitStack() as stack:
        if remote:
            from astroquery.mast import MastMissions
            missions = MastMissions(mission='roman')
            if not callable(getattr(missions, 'get_product', None)):
                raise RuntimeError('MastMissions.get_product unavailable')
            src = missions.get_product(name)
            stack.callback(src.close)
        else:
            src = Path(source).resolve(strict=True)
        dm = rdm.open(src)
        stack.callback(dm.close)
        return _wfi_project(dm, name, ra, dec, scale)

def render_maps(maps, out, scale, target, label):
    """Render background-subtracted, lower-origin WFI maps without resampling the clean RGB."""
    import json
    import re
    import numpy as np
    from PIL import Image
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context

    if not maps or any(not re.fullmatch(r'F\d{3}[A-Z]?', k) for k in maps):
        raise ValueError('Expected WFI imaging filter names')
    names = sorted(maps, key=lambda k: (int(k[1:4]), k))
    shape = maps[names[0]].shape
    if len(shape) != 2 or not all(shape) or any(m.shape != shape for m in maps.values()):
        raise ValueError('Expected matching nonempty 2D arrays')
    h, w = shape
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid arcsec/pixel')
    if target is not None:
        tx, ty = map(float, target)
        if not np.isfinite([tx, ty]).all():
            raise ValueError('Invalid target')
        target = (tx, ty)

    wave = np.array([int(k[1:4]) for k in names])
    t = (wave-wave.min()) / max(1, int(np.ptp(wave)))
    anchors = [[.04,.17,1], [0,.87,1], [.15,1,.21], [1,.53,.02], [1,.06,.02]]
    colors = np.array([np.interp(t, np.linspace(0,1,5), c) for c in zip(*anchors)]).T
    weights = colors / colors.sum(axis=0)
    rgb = np.zeros((h,w,3), 'f') if len(names) >= 3 else None
    common = np.ones(shape, bool)
    meta = dict(label=label, arcsec_per_pixel=scale, target_xy_zero_based=target,
                origin='lower left; PNG rows stored north first', shape_yx=shape,
                coverage='finite per band; RGB requires all bands; transparent clean, slate annotated',
                stretch='u=asinh(max(value,0)/soft)/asinh(white/soft); display=0.025+0.965*tanh(1.45*u)',
                soft_rule='max(4*MAD*1.4826,white/1e6); white=max(p99.95,20*sigma,0.001*peak) or 1',
                mixing='weighted sum of stretched bands per channel; RGB only for >=3 filters', bands={})

    def plate(stem, image, legend, valid):
        # Keep all annotations except the target plus sign outside the data.
        width = max(1200, w)
        height = round(width*h/w)
        dpi = width / 7.5
        top, bottom = round(.083*width), round(.105*width)
        total = height + top + bottom
        bg, ink, accent = '#0b1018', '#e5eef6', '#ffcf72'
        fig = Figure(figsize=(width/dpi, total/dpi), dpi=dpi, facecolor=bg)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0,bottom/total,1,height/total], facecolor='#344052')
        ax.set(xticks=[], yticks=[], xlim=(-.5,w-.5), ylim=(-.5,h-.5))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.imshow(image, origin='lower', interpolation='nearest', aspect='auto')
        def text(x, y, s, size=9, color=ink, align='left'):
            return fig.text(x, y/total, s, color=color, fontsize=size, va='center', ha=align)
        title = text(.02, total-top*.34, label, 12)
        title.set_fontsize(min(12, 12*.77*width/max(1,title.get_window_extent().width)))
        text(.98, total-top*.34, stem, 11, accent, 'right')
        for i, (key, color) in enumerate(legend):
            text(.02+i*.96/len(legend), total-top*.76, key, 8, color)
        # Compass and angular ruler share the same physical scale as the panel.
        footer = fig.add_axes([0,0,1,bottom/total], frameon=False, xticks=[], yticks=[])
        footer.set(xlim=(0,1), ylim=(0,1))
        for dest in [( .09,.81), (.041,.31)]:
            footer.annotate('', dest, (.09,.31), arrowprops=dict(arrowstyle='->',color=ink,lw=1))
        text(.102,.79*bottom,'N'); text(.021,.31*bottom,'E')
        limit = .22*w*scale
        unit = 3600 if limit >= 3600 else 60 if limit >= 60 else 1
        base = 10.**np.floor(np.log10(limit/unit))
        length = max(v*base for v in (1,2,5) if v*base <= limit/unit*(1+1e-12))
        half = length*unit/(2*w*scale)
        footer.plot([.29-half,.29+half],[.32,.32], color=ink, marker='|', lw=1)
        text(.29,.68*bottom, f'{length:g} '+{1:'arcsec',60:'arcmin',3600:'deg'}[unit], align='center')
        text(.98,.32*bottom, f'Slate: no coverage   /   {valid/(w*h):.1%} covered', 8, '#b6c6d9','right')
        if target is not None:
            inside = -.5 <= tx < w-.5 and -.5 <= ty < h-.5
            note = '' if inside else ' (off field)'
            if inside:
                if not image[int(ty+.5),int(tx+.5),3]:
                    note = ' (no coverage)'
                # Four arms span 0.8 arcsec with a 0.2 arcsec central gap.
                inner, outer = 0.1 / scale, 0.4 / scale
                ax.plot([tx-outer, tx-inner], [ty, ty],
                        [tx+inner, tx+outer], [ty, ty],
                        [tx, tx], [ty-outer, ty-inner],
                        [tx, tx], [ty+inner, ty+outer],
                        color='#ff0000', lw=0.55, linestyle='-', solid_capstyle='butt',
                        scalex=False, scaley=False)
            text(.98,.69*bottom,f'Target: ({tx:.1f}, {ty:.1f}) px'+note,8,accent,'right')
        fig.savefig(out/(stem+'.png'), dpi=dpi)
        fig.savefig(out/(stem+'.pdf'), dpi=dpi)
        fig.clear()

    with rc_context({'pdf.fonttype':42, 'font.family':'DejaVu Sans', 'text.usetex':False,
                     'text.parse_math':False, 'savefig.bbox':None, 'savefig.transparent':False,
                     'savefig.facecolor':'auto'}):
        frame = np.empty((h,w,4), np.uint8)
        for i, key in enumerate(names):
            m = maps[key]
            ok = np.isfinite(m)
            common &= ok
            a = m[ok]
            if a.size:
                median, high = np.percentile(a, [50,99.95])
                sigma = float(1.4826*np.median(np.abs(a-float(median))))
                white = max(float(high),20*sigma,.001*float(a.max()),0.) or 1.
            else:
                sigma, white = 0., 1.
            soft = max(4*sigma,white/1e6)
            meta['bands'][key] = dict(finite=int(a.size), sigma=sigma, white=white, soft=soft,
                                      color=colors[i].tolist(), rgb_weight=weights[i].tolist())
            del a
            u = np.where(ok,m,0).astype('f',copy=False)
            np.maximum(u,0,out=u)
            u /= soft
            np.arcsinh(u,out=u)
            u *= 1.45/np.arcsinh(white/soft)
            np.tanh(u,out=u)
            u *= .965
            u += .025
            if rgb is not None:
                for j in range(3):
                    rgb[...,j] += u*float(weights[i,j])
            frame[...,:3] = np.rint(255*u)[...,None]
            frame[...,3] = ok*255
            plate(key,frame,[('Monochrome   /   North up, east left', '#b6c6d9')],int(ok.sum()))
        if rgb is not None:
            frame[...,:3] = np.rint(rgb*255)
            frame[...,3] = 255
            frame[~common] = 0
            Image.fromarray(frame[::-1]).save(out/'RGB_clean.png')
            plate('RGB',frame,list(zip(names,.32+.68*colors)),int(common.sum()))
    (out/'stretch.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')

import argparse,json,sys
from pathlib import Path
from astropy.io import fits
from astropy.wcs import WCS


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Outputs:
  Per-filter FITS retain the input units after median subtraction. NPIX
  counts accepted native pixels, not seconds or inverse variance; NEXP
  counts contributing frames. PNG/PDF plots include RGB for three or more
  filters. See inputs.json, stretch.json and summary.json for details.

Restart:
  No resume or overwrite. inputs.json records progress, not a checkpoint.
  After interruption, rerun from the beginning with a new --out path.

Examples:
  python wfi_mosaic.py 177.00003001549 -62.20691022592 --filters F158 --out preview_auto
  python wfi_mosaic.py 177.00003001549 -62.20691022592 --filters F158 --local ./L2 --out preview_local""")
    from coord import coordinate_float
    p.add_argument('ra',type=coordinate_float,help='ICRS right ascension in decimal degrees (0 <= RA < 360).')
    p.add_argument('dec',type=coordinate_float,help='ICRS declination in decimal degrees (-90 to +90 inclusive).')
    p.add_argument('--filters',nargs='+',type=str.upper,help='Select one or more imaging filters, e.g. F158 F184 (default: all matching bands).')
    p.add_argument('--out',type=Path,help='Directory that does not yet exist (default: coordinate-based preview path).')
    p.add_argument('--local',nargs='+',metavar='PATH',help='Read local L2 *_cal.asdf files or a directory instead of finding and opening products through MAST.')
    p.add_argument('--scale',type=float,default=.3,help='TAN pixel size in arcsec/pixel (0.18 to 3; default: 0.3). Increase to fit the 18-million-pixel mosaic limit.')
    o=p.parse_args()
    ra,dec=o.ra,o.dec
    if not (0<=ra<360 and -90<=dec<=90):p.error('Invalid ICRS coordinates')
    if not .18<=o.scale<=3:p.error('Use 0.18 to 3 arcsec/pixel for overview')
    import coord
    files=coord.resolve(ra,dec,local=o.local,filters=o.filters,level=2)
    if not files:p.error('No WFI L2 coverage at these coordinates and filters')
    out=o.out or coord.output(ra,dec,'preview')
    if len(set(Path(f).name for f in files))!=len(files):p.error('Duplicate products')
    out.mkdir(parents=True,exist_ok=False);stack=[];info=[];maps={}
    for f in files:
        print('Projecting',Path(f).name,flush=True)
        x,y,a,w,m=project_frame(f,not Path(f).is_absolute(),o.ra,o.dec,o.scale)
        if m['assign_wcs']!='COMPLETE': raise ValueError('WCS not complete')
        m.update(left=x,bottom=y);info.append(m);stack.append((x,y,a,w,m))
        (out/'inputs.json').write_text(json.dumps(info,indent=2))
    x0=min(f[0] for f in stack);y0=min(f[1] for f in stack)
    W=max(x+a.shape[1] for x,y,a,w,m in stack)-x0;H=max(y+a.shape[0] for x,y,a,w,m in stack)-y0
    if W*H>18000000:raise ValueError('Increase --scale or verify pointing')
    tan=WCS(naxis=2);tan.wcs.crpix=[1-x0,1-y0];tan.wcs.crval=[o.ra,o.dec];tan.wcs.cdelt=[-o.scale/3600,o.scale/3600];tan.wcs.ctype=['RA---TAN','DEC--TAN']
    qa={}
    for band in sorted(set(m['band'] for m in info)):
        parts=[v for v in stack if v[-1]['band']==band];units={v[-1]['unit'] for v in parts}
        if len(units)!=1:raise ValueError('Mixed units')
        total=np.zeros((H,W),'f');wt=np.zeros_like(total);n=np.zeros((H,W),np.int16)
        for x,y,a,w,m in parts:
            sl=np.s_[y-y0:y-y0+a.shape[0],x-x0:x-x0+a.shape[1]]
            total[sl]+=a*w;wt[sl]+=w;n[sl]+=(w>0)
        if int(wt.sum(dtype=float))!=sum(z[-1]['valid'] for z in parts):raise ValueError('weight mismatch')
        np.divide(total,wt,out=total,where=wt>0);total[wt==0]=np.nan;maps[band]=total
        hdr=tan.to_header();hdr['FILTER']=band;hdr['NINPUT']=len(parts);hdr['HISTORY']='Display only: native center binning, per-frame median removed.'
        hd=fits.PrimaryHDU(total,header=hdr);hd.header['BUNIT']=units.pop()
        fits.HDUList([hd,fits.ImageHDU(wt,header=hdr,name='NPIX'),fits.ImageHDU(n,header=hdr,name='NEXP')]).writeto(out/(band+'.fits'),checksum=True)
        qa[band]=dict(inputs=len(parts),covered=int((n>0).sum()),overlap=int((n>1).sum()));print(band,qa[band],flush=True)
    stack.clear();render_maps(maps,out,o.scale,(-x0,-y0),coord.label(ra,dec))
    (out/'summary.json').write_text(json.dumps(dict(ra=ra,dec=dec,argv=sys.argv,bands=qa,shape=[H,W]),indent=2));print('DONE',out)
if __name__=='__main__':main()