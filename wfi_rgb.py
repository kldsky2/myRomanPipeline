"""Shared display renderer. RGB choices never alter science inputs or FITS."""
import json
import shutil
import numpy as np

PRESETS = {
    'nir': (('F213',), ('F158',), ('F106',)),
    'wide': (('F213',), ('F158',), ('F062',)),
    'galactic': (('F184','F213'), ('F158',), ('F062','F106')),
    'multi': (('F184','F213'), ('F129','F158'), ('F062','F106')),
}


def add_rgb(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--rgb', nargs=3, type=str.upper, metavar=('RED','GREEN','BLUE'),
                       help='Three distinct display filters in exact R G B order, e.g. F213 F158 F106. Does not select science inputs.')
    group.add_argument('--rgb-mode', choices=['auto',*PRESETS,'all'], default='auto',
                       help='Default: nir if available, else longest, middle and shortest. all renders every available preset and a comparison PDF.')


def recipes(names, rgb=None, mode='auto'):
    names = sorted(set(names), key=lambda n: int(n[1:4]))
    def missing(channels):
        return sorted({n for channel in channels for n in channel} - set(names))
    if rgb is not None:
        if len(rgb)!=3 or len(set(rgb))!=3 or mode!='auto':
            raise ValueError('Supply three distinct filters in R G B order without --rgb-mode.')
        channels = tuple((n,) for n in rgb)
        key = 'custom'
    elif mode in PRESETS:
        key,channels = mode,PRESETS[mode]
    elif mode in ('auto','all'):
        if len(names)<3:
            if mode=='all': raise ValueError('RGB requires at least three available bands.')
            return {},{}
        options = {k:v for k,v in PRESETS.items() if not missing(v)}
        if not options:
            options['auto'] = tuple((names[i],) for i in (-1,len(names)//2,0))
        if mode=='all':
            return options,{k:missing(v) for k,v in PRESETS.items() if missing(v)}
        if 'nir' in options: return {'nir':PRESETS['nir']},{}
        return {'auto':tuple((names[i],) for i in (-1,len(names)//2,0))},{}
    else:
        raise ValueError('Unknown RGB mode')
    if missing(channels):
        raise ValueError('Missing RGB filters: '+', '.join(missing(channels))+'; available: '+', '.join(names))
    return {key:channels},{}


def _comparison(out, records):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image
    bounds=[]
    for rec in records.values():
        with Image.open(out/(rec['stem']+'_clean.png')) as im:
            box=im.getchannel('A').getbbox()
            if box:bounds.append(box)
            size=im.size
    # Apply the union bounding box to every panel, without changing any mask.
    box=(min(b[0] for b in bounds),min(b[1] for b in bounds),
         max(b[2] for b in bounds),max(b[3] for b in bounds)) if bounds else (0,0,*size)
    cols=min(2,len(records)); rows=(len(records)+cols-1)//cols
    fig=Figure(figsize=(5.6*cols,min(7.,max(2.,.6+5.5*(box[3]-box[1])/(box[2]-box[0])))*rows),layout='constrained');FigureCanvasAgg(fig)
    for i,(key,rec) in enumerate(records.items(),1):
        ax=fig.add_subplot(rows,cols,i)
        with Image.open(out/(rec['stem']+'_clean.png')) as im:
            crop=im.crop(box)
            crop.thumbnail((1600,1600))
            bg=Image.new('RGB',crop.size,'#344052');bg.paste(crop,mask=crop.getchannel('A'))
            ax.imshow(bg)
        title='   '.join(c+': '+'+'.join(g) for c,g in rec['channels'].items())
        ax.set_title(key.upper()+'  |  '+title,fontsize=9);ax.set_axis_off()
    for suffix in ('pdf','png'):fig.savefig(out/('RGB_Comparison.'+suffix),dpi=240)
    fig.clear()


def render_maps(maps, out, scale, target, label, rgb=None, rgb_mode="auto"):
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

    choices, skipped = recipes(names,rgb,rgb_mode)
    primary = next(iter(choices),None)
    records = {}
    config = dict(requested='custom' if rgb else rgb_mode, primary=primary, recipes=records,
                  skipped_missing_filters=skipped, order='RGB', available=names,
                  coverage='intersection of participating filters only',
                  mixing='equal weight within channel after per-band display stretch; not flux ratios')
    meta = dict(label=label, arcsec_per_pixel=scale, target_xy_zero_based=target,
                origin='lower left; PNG rows stored north first', shape_yx=shape,
                coverage='finite per band; RGB requires selected bands; transparent clean, slate annotated',
                stretch='u=asinh(max(value,0)/soft)/asinh(white/soft); display=0.025+0.965*tanh(1.45*u)',
                soft_rule='max(4*MAD*1.4826,white/1e6); white=max(p99.95,20*sigma,0.001*peak) or 1',
                mixing=config['mixing'], rgb=config, bands={})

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

    def stretch(m,ok,soft,white):
        u = np.where(ok,m,0).astype('f',copy=False)
        np.maximum(u,0,out=u)
        u /= soft
        np.arcsinh(u,out=u)
        u *= 1.45/np.arcsinh(white/soft)
        np.tanh(u,out=u)
        u *= .965
        u += .025
        return u

    with rc_context({'pdf.fonttype':42, 'font.family':'DejaVu Sans', 'text.usetex':False,
                     'text.parse_math':False, 'savefig.bbox':None, 'savefig.transparent':False,
                     'savefig.facecolor':'auto'}):
        frame = np.empty((h,w,4), np.uint8)
        for i, key in enumerate(names):
            m = maps[key]
            ok = np.isfinite(m)
            a = m[ok]
            if a.size:
                median, high = np.percentile(a, [50,99.95])
                sigma = float(1.4826*np.median(np.abs(a-float(median))))
                white = max(float(high),20*sigma,.001*float(a.max()),0.) or 1.
            else:
                sigma, white = 0., 1.
            soft = max(4*sigma,white/1e6)
            meta['bands'][key] = dict(finite=int(a.size), sigma=sigma, white=white, soft=soft)
            del a
            u = stretch(m,ok,soft,white)
            frame[...,:3] = np.rint(255*u)[...,None]
            frame[...,3] = ok*255
            plate(key,frame,[('Monochrome   /   North up, east left', '#b6c6d9')],int(ok.sum()))
        for key,channels in choices.items():
            stem='RGB_'+key.upper() if rgb_mode=='all' else 'RGB'
            common=np.ones(shape,bool)
            frame.fill(0)
            weights={b:[0.,0.,0.] for b in names}
            for j,group in enumerate(channels):
                channel=np.zeros(shape,'f')
                for b in group:
                    ok=np.isfinite(maps[b]);common &= ok
                    pars=meta['bands'][b]
                    channel += stretch(maps[b],ok,pars['soft'],pars['white']) / len(group)
                    weights[b][j]=1./len(group)
                frame[...,j]=np.rint(255*channel)
                del channel
            frame[...,3]=255;frame[~common]=0
            count=int(common.sum())
            if not count:print('WARNING: no common RGB coverage:',key)
            legend=[(c+': '+' + '.join(group),color) for c,group,color in
                    zip('RGB',channels,('#ff8686','#86ff86','#90c5ff'))]
            records[key]=dict(stem=stem,channels=dict(zip('RGB',channels)),weights=weights,valid_pixels=count)
            print(stem, *(k for k,_ in legend), 'common pixels:',count,flush=True)
            Image.fromarray(frame[::-1]).save(out/(stem+'_clean.png'))
            plate(stem,frame,legend,count)
            if key==primary:
                for b in names:meta['bands'][b]['rgb_weight']=weights[b]
                if stem!='RGB':
                    for ext in ('.png','.pdf','_clean.png'):
                        shutil.copyfile(out/(stem+ext),out/('RGB'+ext))
        if rgb_mode=='all':_comparison(out,records)
    (out/'rgb_config.json').write_text(json.dumps(config,indent=2,allow_nan=False)+'\n',encoding='utf8')
    (out/'stretch.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
