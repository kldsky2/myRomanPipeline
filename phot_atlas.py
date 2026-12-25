"""Roman WFI postage-stamp atlases. Array y increases north, x west.

Widths fx, fy are full widths in arcsec, not half widths. Composite ticks
refer to the indicated input PSF, not to a fitted multicolor PSF.
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.backends.backend_pdf import Name, PdfPages
from matplotlib.figure import Figure
from matplotlib.textpath import TextToPath
from matplotlib.font_manager import FontProperties


PIXEL = .04
SIDE = 33 * PIXEL
INK = '#12293d'
TEAL = '#046170'
KEYS = ('field', 'clean', 'residual', 'psf', 'weight', 'count')


def _load(dest, catalog):
    ids = catalog.source_id.astype(str).tolist()
    if not ids or catalog.source_id.isna().any() or len(set(ids)) != len(ids):
        raise ValueError('Expected nonempty catalog with unique source IDs')
    with np.load(dest / 'stack.npz', allow_pickle=False) as z:
        if z['ids'].astype(str).tolist() != ids:
            raise ValueError('Stack IDs or order differ from catalog')
        bands = z['bands'].astype(str).tolist()
        if not bands or len(set(bands)) != len(bands):
            raise ValueError('Expected unique filters')
        shape = (len(ids), len(bands), 33, 33)
        data = {}
        for k in KEYS:
            a = z[k]
            if a.shape != shape:
                raise ValueError(f'{k}: expected {shape}, got {a.shape}')
            data[k] = a
    good = np.ones(shape, bool)
    for k in ('count', 'weight'):
        a = data[k]
        good &= np.isfinite(a) & (a > 0)
    for k in KEYS[:4]:
        a = data[k]
        data[k] = np.where(good & np.isfinite(a), a, np.nan)
    data['coverage'] = np.where(good[:, :, 16, 16], data['count'][:, :, 16, 16], 0)
    del data['weight'], data['count']
    return ids, bands, data


def _width(line, peak):
    half = line[peak] / 2
    width = 0.
    for wing in (line[peak::-1], line[peak:]):
        for j, v in enumerate(wing[1:]):
            if not np.isfinite(v):
                return np.nan
            if v <= half:
                width += j + (wing[j] - half) / (wing[j] - v)
                break
        else:
            return np.nan
    return width * PIXEL


def _fwhm(psf):
    if not np.isfinite(psf).any():
        return np.nan, np.nan
    y, x = np.unravel_index(np.nanargmax(psf), psf.shape)
    if psf[y, x] <= 0:
        return np.nan, np.nan
    return _width(psf[y], x), _width(psf[:, x], y)


def _channels(bands):
    order = sorted(range(len(bands)), key=lambda j: int(bands[j][1:]))
    preferred = ['F213', 'F158', 'F106']
    if all(b in bands for b in preferred):
        return [bands.index(b) for b in preferred]
    if len(order) >= 3:
        return [order[-1], order[len(order)//2], order[0]]
    return []


def _stretch(field, residual):
    # Pool sources and pixels once per band; never auto-scale individual stamps.
    values = np.full((5, field.shape[1]), np.nan)
    for j in range(field.shape[1]):
        f, r = field[:, j], residual[:, j]
        f, r = f[np.isfinite(f)], r[np.isfinite(r)]
        if f.size:
            values[:2, j] = np.percentile(f, [5, 99.7])
        if r.size:
            base = np.median(r)
            values[2:, j] = (base, 1.4826*np.median(abs(r)), 1.4826*np.median(abs(r-base)))
    lo, hi, base, noise, scale = values[:, :, None, None]
    hi[hi <= lo] = np.nan
    noise[noise <= 0] = np.nan
    scale[scale <= 0] = np.nan
    return lo, hi, base, noise, scale


def _tiles(img, rgb, stretch):
    lo, hi, base, noise, scale = stretch
    gray = np.clip(.17 + .81*np.arcsinh(img/(1.6*noise))/np.arcsinh(110), 0, 1)
    channels = [np.repeat(g[..., None], 3, axis=2) for g in gray]
    if rgb:
        v = np.clip((img[rgb]-lo[rgb])/(hi[rgb]-lo[rgb]), 0, 1)
        channels.append(np.moveaxis(np.arcsinh(20*v)/np.arcsinh(20), 0, 2))
    for v in channels:
        pix = np.uint8(255*np.nan_to_num(v))
        pix[~np.isfinite(v).all(axis=2)] = [148, 99, 166]
        yield pix
    # As in the reference, require complete coverage for the positive norm.
    z = np.maximum((img-base)/scale, 0)
    det = np.sqrt(np.sum(z*z, axis=0))
    norm = mpl.colors.AsinhNorm(linear_width=3, vmin=0, vmax=140)
    cmap = mpl.colormaps['inferno'].with_extremes(bad='#77a3bc')
    yield cmap(norm(np.ma.masked_invalid(det)), bytes=True)[..., :3]


def _reference(row, ra, dec):
    # Gnomonic position of the reference relative to the source (degrees in).
    d, d0, dr = np.deg2rad([row.dec, dec, ra-row.ra])
    dot = np.sin(d)*np.sin(d0) + np.cos(d)*np.cos(d0)*np.cos(dr)
    if dot <= 0:
        return np.inf, np.inf
    west = -np.cos(d0)*np.sin(dr)
    north = np.cos(d)*np.sin(d0) - np.sin(d)*np.cos(d0)*np.cos(dr)
    return np.rad2deg([west, north])*3600/dot


def _marks(ax, x, y, widths, offset):
    def stroke(xs, ys, color, lw):
        for c, w in [('black', lw+.84), (color, lw)]:
            ax.plot(xs, ys, color=c, lw=w, solid_capstyle='butt')
    fx, fy = np.asarray(widths)*82/SIDE
    if 0 < fx < 40:
        stroke([x-min(40, fx+10), x-fx], [y, y], 'white', 1.28)
    if 0 < fy < 40:
        stroke([x, x], [y-min(40, fy+10), y-fy], 'white', 1.28)
    if max(abs(v) for v in offset) <= SIDE/2:
        u, v = np.asarray(offset)*82/SIDE
        for c, w in [('black', 2.3), ('#ffe300', 1.45)]:
            ax.plot([x+max(-41, u-5.2), x+min(41, u+5.2), np.nan, x+u, x+u],
                    [y+v, y+v, np.nan, y+max(-41, v-5.2), y+min(41, v+5.2)],
                    color=c, lw=w, solid_capstyle='butt')


def _bookmarks(pdf, ids, per_page, stride=1):
    # PdfPages has no public outline API. Add a linked outline and a new
    # catalog before the backend writes its cross-reference table and trailer.
    file = pdf._file
    file.endStream()
    parent = file.reserveObject('outlines')
    items = [file.reserveObject('source') for _ in ids]
    for i, item in enumerate(items):
        entry = dict(Title=f'{i+1:03d}  {ids[i]}', Parent=parent,
                     Dest=[file.pageList[(i//per_page)*stride], Name('Fit')])
        if i:
            entry['Prev'] = items[i-1]
        if i+1 < len(items):
            entry['Next'] = items[i+1]
        file.writeObject(item, entry)
    file.writeObject(parent, dict(Type=Name('Outlines'), Count=len(ids),
                                  First=items[0], Last=items[-1]))
    file.rootObject = file.reserveObject('catalog with bookmarks')
    file.writeObject(file.rootObject, dict(Type=Name('Catalog'), Pages=file.pagesObject,
                                           Outlines=parent, PageMode=Name('UseOutlines')))


def _page(labels, gutter, title, legend, foot, number):
    width = gutter + 89*len(labels) + 12
    fig = Figure(figsize=(width/72, 834/72), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, 834))
    ax.set_axis_off()
    def label(x, y, text, size=10, bold=False, color=INK, align='left', limit=None):
        weight = 'bold' if bold else 'normal'
        if limit:
            prop = FontProperties(size=size, weight=weight)
            length = TextToPath().get_text_width_height_descent(text, prop, False)[0]
            size *= min(1, limit/max(1, length))
        ax.text(x, y, text, fontsize=size, weight=weight, color=color, ha=align, parse_math=False)
    label(19, 810, 'Roman WFI   /   '+title, 13, True, limit=width-105)
    label(width-19, 810, number, align='right')
    label(19, 790, legend, 9, limit=width-38)
    ax.plot([19, width-19], [780, 780], color=INK, lw=.7)
    label(19, 762, 'Rank / ID', 11, True)
    for j, name in enumerate(labels):
        label(gutter+41+89*j, 762, name, 11, True, align='center')
    label(19, 26, 'n: center exposure counts in filter order.   Purple / blue-grey: missing data or undefined stretch.', 9, limit=width-38)
    label(19, 12, foot, 9, limit=width-38)
    return fig, ax, label


def render(dest, catalog, ra, dec):
    """Render both books in catalog order. Reference ra and dec are degrees."""
    ids, bands, data = _load(dest, catalog)
    rows = list(catalog.itertuples(index=False))
    offsets = [_reference(r, ra, dec) for r in rows]
    rgb = _channels(bands)
    ref = rgb[1] if rgb else (bands.index('F158') if 'F158' in bands else 0)
    labels = bands + (['RGB'] if rgb else []) + ['Detection']
    legend = 'N up, E left   |   1.32 arcsec per panel   |   White ticks: 1 FWHM   |   Yellow cross: reference center'
    if rgb:
        legend += '   |   RGB: ' + ' / '.join(bands[j] for j in rgb)
    foot = ('RGB and Detection' if rgb else 'Detection') + f' ticks: {bands[ref]}.   Detection: positive-part joint norm, not significance.'
    stretch = _stretch(data['field'], data['residual'])
    widths = np.array([[_fwhm(p) for p in group] for group in data['psf']])
    names = catalog['display'].tolist() if 'display' in catalog else ids
    gutter = max(136, 55+7*max(map(len, names)))
    books = [('Ranked_8', ['clean'], 'Neighbors removed'),
             ('Compare_8', ['field', 'clean'], 'Field above, neighbors removed below')]
    for name, modes, title in books:
        per = 8//len(modes)
        pages = (len(ids)+per-1)//per
        with mpl.rc_context({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans',
                             'text.usetex': False, 'savefig.bbox': None, 'image.composite_image': False}), \
                PdfPages(dest / (name+'.pdf'), metadata={'Title': 'Roman WFI / '+title}) as pdf:
            for start in range(0, len(ids), per):
                number = f'{start//per+1} / {pages}'
                fig, ax, label = _page(labels, gutter, title, legend, foot, number)
                for i in range(start, min(start+per, len(ids))):
                    r = rows[i]
                    nc = data['coverage'][i]
                    for m, mode in enumerate(modes):
                        y = 711-89*((i-start)*len(modes)+m)
                        label(19, y+27, f'{i+1:03d}   {names[i]}', 12, True, limit=gutter-26)
                        label(19, y+12, f'{r.distance_arcsec:.4f} arcsec')
                        label(19, y-2, f'Class {r.class_code}', 9)
                        label(19, y-16, 'Field' if mode == 'field' else 'Deblended', 9, True, TEAL)
                        label(19, y-32, 'n: '+' '.join(str(int(v)) for v in nc), 9,
                              color='#c85012' if min(nc) <= 1 else INK, limit=gutter-26)
                        for j, pix in enumerate(_tiles(data[mode][i], rgb, stretch)):
                            x = gutter+41+89*j
                            ax.imshow(pix, extent=(x-41, x+41, y-41, y+41), origin='lower',
                                      interpolation='none', aspect='auto')
                            _marks(ax, x, y, widths[i, j if j < len(bands) else ref], offsets[i])
                pdf.savefig(fig)
                if not start:
                    fig.savefig(dest / (name+'.png'), dpi=300)
                fig.clear()
            _bookmarks(pdf, names, per)
    index = catalog[['source_id', 'ra', 'dec', 'distance_arcsec', 'class_code']].copy()
    if 'rank_id' in catalog:index['rank_id']=catalog.rank_id
    if 'alias' in catalog:index['alias']=catalog.alias
    index.insert(0, 'rank', np.arange(len(ids))+1)
    index['clean_page'] = 1 + (index['rank']-1)//8
    index['compare_page'] = 1 + (index['rank']-1)//4
    index.to_csv(dest / 'index.csv', index=False, encoding='utf-8-sig')
    table = pd.DataFrame(widths.reshape(-1, 2), columns=['fx', 'fy'])
    table.insert(0, 'band', np.tile(bands, len(ids)))
    table.insert(0, 'source_id', np.repeat(ids, len(bands)))
    if 'rank_id' in catalog:table['rank_id']=np.repeat(catalog.rank_id.to_numpy(),len(bands))
    table.to_csv(dest / 'widths.csv', index=False, encoding='utf-8-sig')
