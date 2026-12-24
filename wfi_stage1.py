#!/usr/bin/env python3
"""Build custom Roman WFI mosaics from L2 images covering an ICRS position.

Unlike the wfi_mosaic.py preview, this uses the official romancal
MosaicPipeline with exposure-time weighted Drizzle on a custom TAN grid.
Outlier detection and source catalogs are disabled. The result is not an
archive L3 skycell. Optional L3 comparisons independently scale each image
to compare morphology, not calibrated flux differences.
"""
import re, argparse, json, csv, gc, hashlib, zipfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def band_of(path, level=2):
    suffix = 'cal' if level == 2 else 'coadd'
    match = re.fullmatch(r'r[a-zA-Z0-9_+.-]+_(f[0-9]{3}[a-z]?)_' + suffix + r'\.asdf', Path(path).name)
    if not match:
        raise ValueError('Invalid WFI product name: ' + str(path))
    return match[1].upper()


def manifest(paths):
    rows = []
    for path in sorted(paths):
        f = Path(path)
        if f.is_absolute():
            stat = f.stat()
            rows.append([path, stat.st_size, stat.st_mtime_ns])
        else:
            if f.name != path:
                raise ValueError('Expected exact MAST filename')
            rows.append([path])
    return rows

from contextlib import contextmanager
@contextmanager
def open_product(p):
    import roman_datamodels as rdm
    if Path(p).is_absolute():
        with rdm.open(str(p)) as dm: yield dm
    else:
        from astroquery.mast import MastMissions
        if Path(p).name != p:raise ValueError('Expected exact MAST filename')
        band_of(p,3 if p.endswith('_coadd.asdf') else 2)
        af=MastMissions(mission='roman').get_product(p)
        try:
            with rdm.open(af) as dm:yield dm
        finally:af.close()

def grid(paths,ra,dec,scale,out):
    import asdf,gwcs
    from gwcs import coordinate_frames as cf
    from astropy.coordinates import ICRS
    from astropy.modeling import models as am
    from astropy import units as u
    w=WCS(naxis=2); w.wcs.ctype=['RA---TAN','DEC--TAN'];w.wcs.crval=[ra,dec];w.wcs.crpix=[1,1];s=scale/3600;w.wcs.cdelt=[-s,s]
    pts=[]
    for f in paths:
        with open_product(f) as dm:
            h,n=dm.data.shape; t=np.linspace(-.5,n-.5,257);lo=np.zeros_like(t)-.5;hi=lo+n
            xx,yy=dm.meta.wcs.invert(ra,dec)
            if not (0<=xx<n and 0<=yy<h):raise ValueError('Off-chip: '+str(f))
            sky=dm.meta.wcs(np.r_[t,t,lo,hi],np.r_[lo,hi,t,t],with_bounding_box=False)
            pts.append(np.array(w.all_world2pix(*sky,0)))
    xy=np.hstack(pts);x,y=map(int,6-np.floor(xy.min(axis=1)));nx,ny=map(int,np.ceil(xy.max(axis=1))+[x+7,y+7]);w.wcs.crpix=[x+1,y+1]
    if nx*ny>26000000: raise ValueError('Grid too large; increase --scale')
    tr=(am.Shift(-x)&am.Shift(-y)) | (am.Scale(-s)&am.Scale(s)) | am.Pix2Sky_TAN() | am.RotateNative2Celestial(ra,dec,180)
    gw=gwcs.WCS(tr,input_frame=cf.Frame2D(name='detector',axes_order=(0,1),unit=(u.pix,u.pix)),output_frame=cf.CelestialFrame(reference_frame=ICRS(),name='world'))
    gw.bounding_box=((-0.5,nx-0.5),(-0.5,ny-0.5));gw.array_shape=(ny,nx)
    if not np.allclose(gw([0,x,nx-1],[0,y,ny-1]),w.all_pix2world([0,x,nx-1],[0,y,ny-1],0),rtol=0,atol=1e-8):raise ValueError('WCS mismatch')
    with asdf.AsdfFile({'wcs':gw}) as af:af.write_to(out/'grid.asdf')
    return w,(ny,nx),(x,y)


def _official_inputs(paths, stack):
    from pathlib import Path
    from astropy import units as u
    import numpy as np
    import roman_datamodels as rdm
    from roman_datamodels.datamodels import ImageModel
    from gwcs import WCS

    if not paths or not all(isinstance(p, str) and (Path(p).is_absolute() or Path(p).name == p) for p in paths):
        raise ValueError('Expected local absolute paths or MAST WFI L2 names')
    models, rows = [], []
    for p in paths:
        d = stack.enter_context(open_product(p))
        m = d.meta
        det, band = str(m.instrument.detector), str(m.instrument.optical_element)
        if not (isinstance(d, ImageModel) and str(m.product_type).lower() == 'l2'
                and m.instrument.name == 'WFI' and m.exposure.type == 'WFI_IMAGE'
                and m.filename == Path(p).name and m.filename.endswith(f'_{det.lower()}_{band.lower()}_cal.asdf')
                and d.data.shape == d.dq.shape == (4088, 4088)
                and isinstance(m.wcs, WCS) and m.cal_step.assign_wcs == 'COMPLETE'):
            raise ValueError('Expected full WFI L2 with assigned GWCS: ' + p)
        flux = str(m.cal_step.get('flux'))
        unit = {'INCOMPLETE': u.DN/u.s, 'COMPLETE': u.MJy/u.sr}.get(flux)
        labels = [m.get('bunit_data'), m.get('bunit_err'), getattr(d.data, 'unit', None), getattr(d.err, 'unit', None)]
        if unit is None or any(u.Unit(str(x)) != unit for x in labels if x is not None):
            raise ValueError('Unknown or inconsistent flux units: ' + p)
        ra, dec = m.wcs(2043.5, 2043.5)
        if not np.isfinite([ra, dec]).all():
            raise ValueError('Invalid center GWCS: ' + p)
        rows.append(dict(path=p, detector=det, band=band, flux=flux, unit=str(unit),
                         center_deg=[float(ra), float(dec)], dq2_present=hasattr(d, 'dq2')))
        models.append(d)
    if len({(r['band'], r['unit']) for r in rows}) != 1 or len({d.meta.filename for d in models}) != len(paths):
        raise ValueError('Mixed filters, inconsistent units or repeated input')
    return models, rows


def _official_coverage(context, weight, n):
    import numpy as np
    ctx = np.asarray(context, dtype=np.uint32)
    if ctx.ndim == 2:
        ctx = ctx[None]
    if ctx.shape != ((n+31)//32, *weight.shape):
        raise ValueError('Unexpected Drizzle context dimensions')
    if n % 32 and np.any(ctx[-1] >> (n % 32)):
        raise ValueError('Drizzle context has unexpected input IDs')
    count = np.zeros(weight.shape, dtype=np.uint16 if n <= 65535 else np.uint32)
    for i in range(n):
        mask = (ctx[i//32] & np.uint32(1 << (i % 32))) != 0
        if not mask.any():
            raise ValueError(f'Input {i} contributed no pixels')
        count += mask
    if not np.isfinite(weight).all() or np.any(weight < 0) or not np.array_equal(count > 0, weight > 0):
        raise ValueError('Invalid weight or context/weight disagreement')
    return count


def official_band(paths, work):
    """Custom Roman mosaic. Caller owns returned arrays/GWCS and product serialization."""
    import json
    from contextlib import ExitStack
    from copy import deepcopy
    from importlib.metadata import version
    import numpy as np
    from gwcs import WCS
    from romancal.datamodels import ModelLibrary
    from romancal.resample.resample_step import ResampleStep

    if not work.is_dir() or any(work.iterdir()):
        raise ValueError('Expected an empty work directory')
    opts = dict(resample_on_skycell=False, in_memory=True, weight_type='exptime', kernel='square',
                pixfrac=1.0, fillval='NAN', good_bits='0', pixmap_stepsize=1, output_wcs=str((work.parent/'grid.asdf').resolve()))
    with ExitStack() as stack:
        models, rows = _official_inputs(paths, stack)
        from romancal.pipeline import MosaicPipeline
        for model,row in zip(models,rows):
            if row['flux']!='COMPLETE':
                k=float(model.meta.photometry.conversion_megajanskys)
                if not np.isfinite(k) or k<=0:raise ValueError('Invalid flux conversion')
                row['conversion']=k
            bad=(~np.isfinite(model.data))|(~np.isfinite(model.err))|(model.err<=0)|(model.dq!=0)
            if getattr(model,'dq2',None) is not None: bad|=model.dq2!=0
            for k in ('data','err','dq','var_rnoise','var_poisson','var_flat'):
                if getattr(model,k,None) is not None and not np.asarray(model[k]).flags.writeable:model[k]=np.array(model[k],copy=True)
            model.dq[bad]|=np.uint32(1)
        pipe=MosaicPipeline();pipe.resample_on_skycell=False;pipe.source_catalog.skip=True
        pipe.outlier_detection.skip=True
        for key,val in opts.items():setattr(pipe.resample,key,val)
        result=stack.enter_context(pipe.process(ModelLibrary(models))[0])
        if result.meta.cal_step.resample != 'COMPLETE':
            raise RuntimeError('ResampleStep incomplete')
        data, weight = np.array(result.data, copy=True), np.array(result.weight, copy=True)
        wcs = deepcopy(result.meta.wcs)
        if data.ndim != 2 or weight.shape != data.shape or not isinstance(wcs, WCS) or wcs.array_shape != data.shape:
            raise ValueError('Mosaic arrays/GWCS mismatch')
        nexp = _official_coverage(result.context, weight, len(paths))
        bad = int(np.count_nonzero((weight > 0) & ~np.isfinite(data)))
        if bad == np.count_nonzero(weight):
            raise ValueError('No finite weighted pixels')
    ny, nx = data.shape
    x, y = (nx-1)/2, (ny-1)/2
    err = float(np.hypot(*(np.asarray(wcs.invert(*wcs(x, y))) - [x, y])))
    if not err < 0.01:
        raise ValueError('Output GWCS round-trip failed')
    meta = dict(unit='MJy/sr', unit_basis='RomanCal FluxStep',
                band=rows[0]['band'], inputs=rows, method='MosaicPipeline (outlier and catalog skipped)',
                options=opts, versions={k: version(k) for k in ('romancal','roman_datamodels','stcal','drizzle','gwcs')},
                shape=list(data.shape), coverage='Drizzle context input bits; not seconds',
                nexp_hist=np.bincount(nexp.ravel(), minlength=len(paths)+1).tolist(),
                weighted_nonfinite=bad, center_roundtrip_px=err, dq_policy='strict DQ and DQ2; positive finite ERR')
    with (work/'official_meta.json').open('x', encoding='utf8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, allow_nan=False)
    return data, weight, nexp, wcs, meta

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

def plates1(maps, weights, counts, out, scale, target, label):
    """After render_maps, add clean LA images, coverage and target plates.

    Input grid is the same north-up, east-left TAN plane, lower origin,
    zero-based (x,y), arcsec/pixel. NEXP counts contributing inputs. A missing
    or off-field target selects the field center, explicitly labelled.
    """
    import numpy as np
    from PIL import Image
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import BoundaryNorm, Normalize, ListedColormap

    if not maps or maps.keys() != weights.keys() or maps.keys() != counts.keys():
        raise ValueError('Expected matching nonempty band sets')
    names = sorted(maps, key=lambda b: (int(b[1:4]), b))
    shape = maps[names[0]].shape
    if len(shape) != 2 or not all(shape) or any(a.shape != shape for d in (maps, weights, counts) for a in d.values()):
        raise ValueError('Expected matching nonempty 2D arrays')
    h, w = shape
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid arcsec/pixel')
    x, y = (w-1)/2, (h-1)/2
    focus = 'Field center (no target)'
    if target is not None:
        tx, ty = map(float, target)
        if not np.isfinite([tx, ty]).all():
            raise ValueError('Invalid target')
        if -.5 <= tx < w-.5 and -.5 <= ty < h-.5:
            x, y, focus = tx, ty, 'Target'
        else:
            focus = 'Field center (target off field)'
    columns = names.copy()
    if len(names) >= 3:
        columns.append('RGB')
        with Image.open(out/'RGB_clean.png') as im:
            if im.size != (w, h) or im.mode != 'RGBA':
                raise ValueError('Expected matching render_maps RGBA output')
            rgb = np.asarray(im)[::-1]

    def maximum(data, integer=False):
        high = 0.
        for a in data.values():
            good = a[np.isfinite(a)]
            if good.size:
                if good.min() < 0 or (integer and np.any(good != np.floor(good))):
                    raise ValueError('Expected nonnegative weights and integer coverage')
                high = max(high, float(good.max()))
        return high or 1.

    nc, nw = int(maximum(counts, True)), maximum(weights)
    bg, blank, ink, gold = '#0b1018', '#344052', '#e5eef6', '#ffcf72'
    n = len(names)

    def figure(width, height, title, note):
        fig = Figure(figsize=(width, height), dpi=180, facecolor=bg)
        FigureCanvasAgg(fig)
        t = fig.text(.025, 1-.32/height, label, fontsize=15, va='center')
        t.set_fontsize(min(15, 15*.48*fig.bbox.width/max(t.get_window_extent().width, 1)))
        fig.text(.975, 1-.32/height, title, ha='right', va='center', fontsize=13, color=gold)
        fig.text(.5, .23/height, 'North up  /  East left     |     '+note, ha='center', va='center', fontsize=9)
        return fig

    def save(fig, stem):
        for suffix in ('.png', '.pdf'):
            fig.savefig(out/(stem+suffix), dpi=180)
        fig.clear()

    def coverage():
        fig = figure(max(8,3*n+1.6), 7.1, 'Coverage and weight', 'Zero = no coverage     |     Slate = invalid')
        axes = fig.subplots(2, n, squeeze=False)
        fig.subplots_adjust(left=.035, right=.87, bottom=.09, top=.85, wspace=.045, hspace=.14)
        for row, (data, high, palette, title) in enumerate((
                (counts, nc, 'viridis', 'Exposures (NEXP)'),
                (weights, nw, 'inferno', 'Drizzle weight (exptime)'))):
            ticks = None
            norm = Normalize(0, high)
            cmap = palette
            if row == 0:
                ticks = np.unique(np.linspace(0, nc, min(nc+1, 7)).round().astype(int))
                if nc <= 12:
                    from matplotlib import colormaps
                    cmap = ListedColormap(colormaps[palette](np.linspace(0, 1, nc+1)))
                    norm = BoundaryNorm(np.arange(nc+2)-.5, nc+1)
            for ax, b in zip(axes[row], names):
                image = ax.imshow(data[b], origin='lower', interpolation='nearest', cmap=cmap, norm=norm)
                ax.set(xticks=[], yticks=[])
                if not row:
                    ax.set_title(b, fontsize=11)
            bar = fig.add_axes([.892, .54 if not row else .135, .014, .29])
            fig.colorbar(image, cax=bar, ticks=ticks, label=title)
        save(fig, 'coverage_weight')

    def gray(m):
        # Match render_maps including its float32 operations and rounding.
        ok = np.isfinite(m)
        a = m[ok]
        sigma, white = 0., 1.
        if a.size:
            median, high = np.percentile(a, [50, 99.95])
            sigma = float(1.4826*np.median(np.abs(a-float(median))))
            white = max(float(high), 20*sigma, .001*float(a.max()), 0.) or 1.
        soft = max(4*sigma, white/1e6)
        u = np.where(ok, m, 0).astype('f', copy=False)
        np.maximum(u, 0, out=u)
        u /= soft
        np.arcsinh(u, out=u)
        u *= 1.45/np.arcsinh(white/soft)
        np.tanh(u, out=u)
        u *= .965
        u += .025
        return np.stack((np.rint(255*u).astype('u1'), ok.astype('u1')*255), axis=-1)

    def zoom():
        fig = figure(max(8,3*len(columns)+1.25), 10, 'Target zoom',
                     f'{focus} at ({x:.1f}, {y:.1f}) px     |     Slate = no coverage')
        axes = fig.subplots(3, len(columns), squeeze=False)
        fig.subplots_adjust(left=.09, right=.985, bottom=.065, top=.89, wspace=.035, hspace=.055)
        sides = min(h, w)/np.array([3., 9., 27.])
        for col, b in enumerate(columns):
            frame = rgb if b == 'RGB' else gray(maps[b])
            if b != 'RGB':
                Image.fromarray(frame[::-1]).save(out/(b+'_clean.png'))
            axes[0, col].set_title(b, fontsize=12)
            for ax, side in zip(axes[:, col], sides):
                r = side/2
                i, j = max(0, int(x-r)), min(w, int(x+r)+2)
                k, l = max(0, int(y-r)), min(h, int(y+r)+2)
                cut = frame[k:l, i:j]
                if b != 'RGB':
                    cut = cut[..., [0, 0, 0, 1]]
                ax.imshow(cut, origin='lower', extent=(i-.5, j-.5, k-.5, l-.5), interpolation='nearest')
                ax.set(xlim=(x-r, x+r), ylim=(y-r, y+r), xticks=[], yticks=[])
                if not col:
                    ax.set_ylabel(f'{side*scale:.3g} arcsec wide', fontsize=10, labelpad=12)
                # Four arms span 0.8 arcsec with a 0.2 arcsec central gap.
                inner, outer = 0.1 / scale, 0.4 / scale
                ax.plot([x-outer, x-inner], [y, y],
                        [x+inner, x+outer], [y, y],
                        [x, x], [y-outer, y-inner],
                        [x, x], [y+inner, y+outer],
                        color='#ff0000', lw=0.55, linestyle='-', solid_capstyle='butt',
                        scalex=False, scaley=False)
                limit = .26*side*scale
                base = 10.**np.floor(np.log10(limit))
                length = max(f*base for f in (1, 2, 5) if f*base <= limit*(1+1e-12))
                start = x-.44*side
                for color, lw in (('black', 3), ('white', 1.5)):
                    ax.plot([start, start+length/scale], [y-.435*side]*2, lw=lw, color=color, solid_capstyle='butt')
                ax.text(start, y-.405*side, f'{length:g} arcsec', fontsize=8, color='white',
                        bbox=dict(facecolor=bg, alpha=.72, edgecolor='none', pad=1))
        save(fig, 'target_zoom')

    with rc_context({'pdf.fonttype':42, 'font.family':'DejaVu Sans', 'text.usetex':False,
                     'text.parse_math':False, 'text.color':ink, 'axes.labelcolor':ink,
                     'axes.edgecolor':blank, 'axes.facecolor':blank, 'ytick.color':ink,
                     'savefig.bbox':None, 'savefig.transparent':False, 'savefig.facecolor':'auto'}):
        coverage()
        zoom()


def put(path,hdus):
    tmp=path.with_suffix('.part');fits.HDUList(hdus).writeto(tmp,checksum=True,overwrite=True);tmp.replace(path)

def rebin_ref(data,weight,gw,tan,shape,scale):
    # Display comparison: average valid L3 centers within each output pixel.
    ra,dec=tan.wcs.crval;g=_wfi_grid(gw,data.shape,ra,dec,scale)
    (x,y),(h,w)=g[:2];left,base=np.rint(tan.wcs.crpix-1).astype(int)+[x,y]
    total=np.zeros(h*w,'d');cnt=np.zeros(h*w,'i')
    for sl,ids in _wfi_strips(g,data.shape[1]):
        v=data[sl];wt=weight[sl];ok=(wt>0)&np.isfinite(v)&np.isfinite(wt)
        np.add.at(total,ids[ok],v[ok]);np.add.at(cnt,ids[ok],1)
    a=np.full(shape,np.nan,'f');j,i=np.where(cnt.reshape(h,w)>0);k=j*w+i;j+=base;i+=left
    ok=(j>=0)&(i>=0)&(j<shape[0])&(i<shape[1]);a[j[ok],i[ok]]=total[k[ok]]/cnt[k[ok]]
    return a

def getref(path,tan,shape,scale,inputs):
    name=Path(path).name
    with open_product(path) as m:
        meta=m.meta;band=band_of(name,3)
        if str(meta.filename)!=name or str(meta.instrument.optical_element)!=band or type(m).__name__!='MosaicModel':raise ValueError('Reference identity mismatch')
        members=[]
        for table in meta.get('individual_image_meta',{}).values():
            if 'filename' in getattr(table,'colnames',[]):members.extend(map(str,table['filename']))
        a=rebin_ref(m.data,m.weight,meta.wcs,tan,shape,scale)
        rec=dict(name=name,version=str(meta.get('calibration_software_version')),shape=list(m.data.shape),unit=str(meta.get('bunit_data','not_explicit')),members=sorted(set(members)),input_match=(set(members)=={Path(n).name for n in inputs}) if members else None)
        return a,rec

def compare(b,d,ref,out,tan,scale,rec,stem,label):
    import matplotlib.pyplot as plt
    valid=np.isfinite(d)&np.isfinite(ref);y,x=np.where(valid)
    if len(x)<100:raise ValueError('No meaningful common coverage')
    bounds=np.s_[y.min():y.max()+1,x.min():x.max()+1];mask=valid[bounds]
    # Dimensionless morphology; not calibrated difference photometry.
    arr=[];norm=[]
    for z in (d,ref):
        a=np.where(mask,z[bounds],np.nan).astype('d');lo,hi=np.percentile(a[mask],[50,99.8]);norm.append([float(lo),float(hi)])
        if hi<=lo:raise ValueError('No contrast')
        arr.append((a-lo)/(hi-lo))
    a,c=arr;diff=a-c;v=diff[mask];med=np.median(v);mad=1.4826*np.median(np.abs(v-med));lim=max(float(np.percentile(abs(v),99)),1e-6)
    rho=np.corrcoef(np.clip(a[mask],-1,1),np.clip(c[mask],-1,1))[0,1]
    rec.update(band=b,common_pixels=int(len(x)),custom_pixels=int(np.isfinite(d).sum()),reference_pixels_in_grid=int(np.isfinite(ref).sum()),common_arcmin2=len(x)*scale**2/3600,clipped_pearson=float(rho),median_delta=float(med),robust_sigma=float(mad),p50_p998=norm)
    hdr=tan.to_header();hdr['FILTER']=b;hdr['HISTORY']='Reference binned by native center; see metrics JSON for scaling.'
    full=np.full(d.shape,np.nan,'f');full[bounds]=diff
    put(out/(stem+'_compare.fits'),[fits.PrimaryHDU(ref,header=hdr),fits.ImageHDU(full,header=hdr,name='NORMDIFF'),fits.ImageHDU(valid.astype('u1'),header=hdr,name='COMMON')])
    with plt.rc_context({'font.family':'STIXGeneral','font.size':10,'pdf.fonttype':42,'axes.linewidth':.7}):
        fig,axes=plt.subplots(1,3,figsize=(11,4.1),layout='constrained')
        for ax,p,title in zip(axes,[a,c,diff],['Custom '+b,'Archive L3 '+b,'Custom minus L3']):
            sub=p is diff;hh,ww=p.shape;ext=np.array([-.5,ww-.5,-.5,hh-.5])*scale/60
            z=p if sub else np.arcsinh(20*p)/np.arcsinh(20)
            im=ax.imshow(z,origin='lower',extent=ext,vmin=-lim if sub else -.04,vmax=lim if sub else 1,cmap='RdBu_r' if sub else 'gray',interpolation='nearest');ax.set_facecolor('#a8acb1');ax.set_title(title);ax.set_xlabel('West offset (arcmin)');ax.tick_params(direction='in',top=True,right=True)
            if ax is axes[0]:ax.set_ylabel('North offset (arcmin)')
            if sub:fig.colorbar(im,ax=ax,shrink=.7,label='Normalized difference')
        fig.suptitle(label)
        fig.supxlabel('Common valid area only  |  P50 to P99.8 scaled independently  |  N up, E left  |  r = %.3f'%rho,fontsize=10)
        for ext in ['png','pdf']:fig.savefig(out/(stem+'_compare.'+ext),dpi=240)
        plt.close(fig)
    (out/(stem+'_metrics.json')).write_text(json.dumps(rec,indent=2,allow_nan=False));return rec



# Released scripts whose input selection and Drizzle settings were checked
# against this release. Unknown versions may be replotted but not resumed.
COMPATIBLE_SCRIPTS = {
    '6873531c954b0884ab4a2b296c5d67215bed34f4746514faffb381411a7e7ecf',
    '1fea16376b63be3a2617a9c69021878524a351a9f6850e53f8acd72834c53887',
    'c4e764e269cfd5f3a6c3e395e924bfc2a383e7ef041b89de58107216a6e0c002',
    '4bce8c9d27ff24f83d192c2e987b2ef311f0156fb9706fbaef6fbc0a0fd44a62',
}


def check_output(out, resume=False, overwrite=False):
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError('Use a real output directory, not a symlink or file.')
    if not out.exists() or not any(out.iterdir()):
        if resume:
            raise ValueError('No mosaic to resume. Omit --resume for a new run.')
        return None
    if not (resume or overwrite):
        raise ValueError(f'{out} is not empty. Use --plot-only for existing FITS, '
                         '--resume for a matching run, or choose a new --out.')
    cfg = out/'config.json'
    if not cfg.is_file() or cfg.is_symlink():
        raise ValueError('No mosaic config.json; choose a new --out. Nothing was overwritten.')
    old = json.loads(cfg.read_text())
    if not isinstance(old,dict) or not {'ra','dec','files','l3_files','version','scale','no_l3','script'} <= old.keys():
        raise ValueError('Unrecognized mosaic directory. Choose a new --out.')
    if overwrite and any(out.resolve() in (p,*p.parents) for p in
                         (Path.cwd(),Path.home(),Path(__file__).resolve())):
        raise ValueError('Cannot replace a working, home or code directory or its ancestors.')
    return old


def prepare_output(out, conf, resume, overwrite=False):
    from uuid import uuid4
    old = check_output(out, resume, overwrite)
    if resume:
        mismatch = sorted(k for k in set(old)|set(conf) if old.get(k)!=conf.get(k))
        if mismatch == ['script'] and old['script'] in COMPATIBLE_SCRIPTS:
            print('Resuming a compatible earlier version; original config.json retained.')
            mismatch = []
        if mismatch:
            raise ValueError('Cannot resume; changed: '+', '.join(mismatch)+'. Use a new --out.')
        return
    if old is not None:
        for row in conf['files'] + conf['l3_files']:
            if out.resolve() in Path(row[0]).resolve().parents:
                raise ValueError('Cannot overwrite a directory containing an input product.')
        backup = out.with_name(out.name+'.backup-'+uuid4().hex[:12])
        out.rename(backup)
        print('Previous run preserved at',backup,flush=True)
    if not out.exists():
        out.mkdir(parents=True)
    elif any(out.iterdir()):
        raise ValueError('Output directory changed during setup. Choose a new --out.')
    with (out/'config.json').open('x') as stream:
        json.dump(conf,stream,indent=2,allow_nan=False)


def run():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Outputs:
  grid.asdf, config.json and per-filter FITS (MJy/sr, WEIGHT, NEXP).
  review.zip collects plots and reports, not FITS or ASDF. RGB requires
  at least three filters. Check summary.json for skipped or failed L3 tests.

Restart:
  --plot-only reads config.json and finished FITS without archive access.
  It writes plots_* under --out without modifying the original products.
  --resume requires matching coordinates, scale, inputs, L3 mode, romancal
  version and an identical or explicitly compatible script.
  Existing band FITS must pass checksum checks. Partial bands restart from
  scratch; the grid, plots and requested comparisons run again.

Examples:
  python wfi_stage1.py 267.278701 -27.542513 --out ./mosaic --plot-only
  python wfi_stage1.py 177.00003001549 -62.20691022592 --filters F158 --l2 ./L2 --l3 ./L3 --out stage1_local""")
    from coord import coordinate_float
    p.add_argument('ra',type=coordinate_float,help='ICRS right ascension in decimal degrees (0 <= RA < 360).')
    p.add_argument('dec',type=coordinate_float,help='ICRS declination in decimal degrees (-90 to +90 inclusive).')
    p.add_argument('--filters',nargs='+',type=str.upper,help='Select one or more imaging filters, e.g. F158 F184 (default: all matching bands).')
    p.add_argument('--out',type=Path,help='New or empty directory, or a previous run for --resume, --plot-only or --overwrite.')
    p.add_argument('--l2',type=Path,metavar='DIR',help='Read local L2 *_cal.asdf images instead of querying MAST. With all-local L2, L3 comparison is off unless --l3 is given.')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--l3',type=Path,metavar='DIR',help='Compare with local L3 *_coadd.asdf files instead of the MAST coadds normally sought for archive L2 inputs.')
    group.add_argument('--no-l3',action='store_true',help='Skip L3 lookup and comparison; still build the L2 mosaics.')
    p.add_argument('--scale',type=float,default=None,help='TAN pixel size in arcsec/pixel (0.18 to 0.50; default: 0.22). Increase to fit the 26-million-pixel grid limit.')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--plot-only', action='store_true', help='Offline redraw from existing FITS. Use only RA, DEC and --out.')
    mode.add_argument('--overwrite', action='store_true', help='Move the previous mosaic to a sibling backup before rebuilding.')
    mode.add_argument('--resume',action='store_true',help='Reuse completed bands in the same output directory, not individual pipeline steps.')
    mode.add_argument('--check',action='store_true',help='Open L2 inputs and test a temporary grid only. May access MAST; no persistent output, Drizzle or L3 lookup.')
    o=p.parse_args()
    ra,dec=o.ra,o.dec
    if not (0<=ra<360 and -90<=dec<=90):p.error('Invalid ICRS coordinates')
    import coord, sys
    out=(o.out or coord.output(ra,dec,'stage1')).absolute()
    if o.plot_only:
        if o.filters or o.l2 or o.l3 or o.no_l3 or o.scale is not None:
            p.error('--plot-only uses the saved scale and inputs. Supply only RA DEC and --out.')
        import matplotlib
        matplotlib.use('Agg')
        from mosaic_replot import plot_only
        try:
            plot_only(out,ra,dec,sys.modules[__name__])
        except (ValueError,KeyError,OSError,TypeError) as exc:
            p.error(str(exc))
        return
    if o.scale is None:o.scale=.22
    if not .18<=o.scale<=.5:p.error('scale must be 0.18 to 0.50 arcsec/pixel')
    if not o.check:
        try:check_output(out,o.resume,o.overwrite)
        except (ValueError,OSError) as exc:p.error(str(exc))
    paths=sorted(coord.resolve(ra,dec,local=o.l2,filters=o.filters,level=2))
    if not paths:p.error('No WFI L2 coverage at these coordinates and filters')
    if len({Path(f).name for f in paths})!=len(paths):p.error('Duplicate L2 products')
    bands=sorted({band_of(f) for f in paths})
    print('L2',len(paths),bands,flush=True)
    if o.check:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            print('Grid:',grid(paths,ra,dec,o.scale,Path(tmp))[1:])
        return
    import matplotlib
    matplotlib.use('Agg')
    import romancal
    label=coord.label(ra,dec)
    if o.l3 is None and all(Path(path).is_absolute() for path in paths): o.no_l3=True
    coadds=[] if o.no_l3 else sorted(coord.resolve(ra,dec,local=o.l3,filters=bands,level=3))
    coadds=[f for f in coadds if band_of(f,3) in bands]
    if len({Path(f).name for f in coadds})!=len(coadds):p.error('Duplicate L3 products')
    missing=sorted(set(bands)-{band_of(f,3) for f in coadds})
    if missing:print('Skipping L3:',missing,'(disabled)' if o.no_l3 else '(no coverage)')
    conf=dict(ra=ra,dec=dec,files=manifest(paths),l3_files=manifest(coadds),no_l3=o.no_l3,
              scale=o.scale,version=romancal.__version__,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:prepare_output(out,conf,o.resume,o.overwrite)
    except (ValueError,OSError) as exc:p.error(str(exc))
    if o.resume:
        (out/'resume.json').write_text(json.dumps(conf, indent=2, allow_nan=False))
    tan,shape,target=grid(paths,ra,dec,o.scale,out);print('Common TAN',shape,target,flush=True)
    maps={};weights={};counts={};stats={};refs=[];errors={}
    for b in bands:
        dest=out/(b+'.fits');files=[f for f in paths if band_of(f)==b]
        if dest.is_symlink():raise ValueError('Refusing a linked FITS product')
        print('Reuse' if dest.exists() else 'Drizzle', b, flush=True)
        if not dest.exists():
            import tempfile
            work=Path(tempfile.mkdtemp(prefix=b+'_',dir=out));d,w,n,g,meta=official_band(files,work)
            if d.shape!=shape or not np.allclose(g(*target),[ra,dec],atol=1e-7,rtol=0):raise ValueError('Wrong output WCS')
            d[(w<=0)|~np.isfinite(d)]=np.nan
            h=tan.to_header();h['FILTER']=b;h['NINPUT']=len(files);h['PIXSCALE']=o.scale;h['HISTORY']='Flux, SkyMatch, Drizzle; strict DQ; outlier/catalog steps disabled'
            sci=fits.PrimaryHDU(d,header=h);sci.header['BUNIT']=meta['unit']
            put(dest,[sci,fits.ImageHDU(w,header=h,name='WEIGHT'),fits.ImageHDU(n,header=h,name='NEXP')]);del d,w,n,g,sci;gc.collect()
        from mosaic_replot import _read
        _, _, (d,w,n) = _read(dest,b,(ra,dec),o.scale,(shape,tuple(target)),len(files))
        if not np.array_equal(n>0,w>0) or not np.array_equal(np.isfinite(d),n>0):
            raise ValueError('Inconsistent mosaic coverage: '+b)
        weights[b]=w;counts[b]=n;bg=float(np.nanmedian(d));maps[b]=d-bg
        stats[b]=dict(valid=int(np.isfinite(d).sum()),overlap=int((n>=2).sum()),display_bg=bg,target_nexp=int(n[target[1],target[0]]))
        print(stats[b],flush=True)
        del d,w,n
    render_maps(maps,out,o.scale,target,label);plates1(maps,weights,counts,out,o.scale,target,label);weights.clear();counts.clear();gc.collect()
    for b in bands:
        inputs=[f for f in paths if band_of(f)==b]
        matches=[f for f in coadds if band_of(f,3)==b]
        for i,path in enumerate(matches,1):
            stem=b if len(matches)==1 else f'{b}_{i:03d}'
            print('Compare',stem,Path(path).name,flush=True)
            try:
                ref,rec=getref(path,tan,shape,o.scale,inputs)
                refs.append(compare(b,fits.getdata(out/(b+'.fits')),ref,out,tan,o.scale,rec,stem,label))
            except Exception as exc:
                import traceback
                errors[stem]=[type(exc).__name__,[(v.name,v.lineno) for v in traceback.extract_tb(exc.__traceback__)[-5:]]]
                print('L3 failed:',stem,errors[stem],flush=True)
            finally:
                ref=None
                gc.collect()
    if refs:
        with (out/'L3_compare.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(refs[0]));wr.writeheader();wr.writerows(refs)
    (out/'summary.json').write_text(json.dumps(dict(stats=stats,skipped_l3=missing,archive_comparisons=len(refs),errors=errors),indent=2))
    with zipfile.ZipFile(out/'review.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.relative_to(out).parts[0].startswith('plots_'):continue
            if f.suffix in ('.png','.json','.csv','.pdf') and not any(f.stem in (key+'_compare',key+'_metrics') for key in errors):z.write(f,f.relative_to(out))
    if errors:raise SystemExit('Incomplete L3 comparison. Review summary.json; retry with --resume')
    print('DONE',out/'review.zip',len(refs),'archive comparisons')
if __name__=='__main__':run()