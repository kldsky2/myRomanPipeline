"""Extract a local ICRS stamp without resampling science pixels."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from astropy.wcs.utils import fit_wcs_from_points
import astropy.units as u

PLANES = ('ERR', 'DQ', 'DQ2', 'NEXP', 'COVERAGE', 'BADMASK', 'MASK', 'WHT', 'WEIGHT', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT')


def position(ra, dec):
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError('Invalid ICRS coordinates')
    return SkyCoord(ra, dec, unit='deg')


@contextmanager
def image(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == '.asdf':
        import asdf
        with asdf.open(path) as af:
            tree = af.tree.get('roman', af.tree)
            meta = tree.get('meta', {})
            wcs = meta.get('wcs', tree.get('wcs'))
            inferred = None
            if str(meta.get('product_type','')).lower()=='l2' and meta.get('instrument',{}).get('name')=='WFI':
                inferred={'COMPLETE':'MJy/sr','INCOMPLETE':'DN/s'}.get(meta.get('cal_step',{}).get('flux'))
            planes = {}
            for name in ('SCI', *PLANES):
                key = 'data' if name == 'SCI' else name.lower()
                data = tree.get(key)
                if data is not None:
                    unit = getattr(data, 'unit', None) or meta.get('bunit_' + key)
                    if not unit and name in ('SCI','ERR'):unit=inferred
                    planes[name] = (data, str(unit) if unit else '')
            yield wcs, planes
    else:
        with fits.open(path, memmap=False) as hdus:
            sci = hdus['SCI'] if 'SCI' in hdus else hdus[0]
            wcs = WCS(sci.header, hdus)
            if not wcs.is_celestial or wcs.cpdis1 or wcs.cpdis2 or wcs.det2im1 or wcs.det2im2 or wcs.wcs.tab:
                raise ValueError('Expected celestial FITS WCS without lookup tables')
            planes = {'SCI': (sci.data, sci.header.get('BUNIT', ''))}
            for key in PLANES:
                if key in hdus:
                    planes[key] = (hdus[key].data, hdus[key].header.get('BUNIT', ''))
            yield wcs, planes


def stamp_wcs(wcs, slices, shape, tolerance):
    sy, sx = slices
    if isinstance(wcs, WCS):
        local = wcs.slice(slices)
        method = 'SLICE'
    else:
        if min(shape) < 4:
            raise ValueError('GWCS fitting needs at least four pixels per axis')
        y, x = np.meshgrid(*[np.linspace(0, n-1, min(n, 12)) for n in shape], indexing='ij')
        sky = wcs.pixel_to_world(x.ravel()+sx.start, y.ravel()+sy.start).icrs
        local = fit_wcs_from_points((x.ravel(), y.ravel()), sky, sip_degree=2)
        method = 'TAN-SIP'
    local = WCS(local.to_header(relax=True))
    peak = 0.
    for first in range(0, shape[0], 64):
        y, x = np.mgrid[first:min(first+64, shape[0]), :shape[1]]
        ref = wcs.pixel_to_world(x+sx.start, y+sy.start)
        residual = ref.separation(local.pixel_to_world(x, y)).arcsec
        if not np.all(np.isfinite(residual)):
            raise ValueError('Nonfinite WCS residual')
        peak = max(peak, float(residual.max()))
    if not np.isfinite(tolerance) or not 0 <= peak <= tolerance:
        raise ValueError(f'WCS error {peak:g} arcsec exceeds tolerance')
    return local, method, peak


def cutout(path, ra, dec, size=101, tolerance=0.01):
    target = position(ra, dec)
    if not isinstance(size, int) or size < 1:
        raise ValueError('Expected a positive integer width')
    with image(path) as (wcs, planes):
        if 'SCI' not in planes or not hasattr(wcs, 'world_to_pixel'):
            raise ValueError('Missing science data or supported WCS')
        data = planes['SCI'][0]
        if len(data.shape) != 2 or any(v.shape != data.shape for v, _ in planes.values()):
            raise ValueError('Expected matching two-dimensional planes')
        x, y = map(float, wcs.world_to_pixel(target))
        ny, nx = data.shape
        if not (-.5 <= x < nx-.5 and -.5 <= y < ny-.5):
            raise ValueError('Target outside image')
        dummy = np.broadcast_to(0, data.shape)
        stamp = Cutout2D(dummy, (x, y), size, mode='trim')
        slices = stamp.slices_original
        local, method, peak = stamp_wcs(wcs, slices, stamp.shape, tolerance)
        header = local.to_header(relax=True)
        header.update(WCSMODE=method, WCSERR=(peak, 'Maximum pixel-center error [arcsec]'),
                      TARGRA=float(ra), TARGDEC=float(dec), XORIGIN=slices[1].start, YORIGIN=slices[0].start,
                      REQSIZE=size, TRIMMED=stamp.shape != (size, size))
        header['PARENT'] = Path(path).name
        if Path(path).suffix.lower()=='.asdf':
            header.add_history('BUNIT may be inferred from WFI L2 FluxStep; inspect parent.')
        else:
            with fits.open(path) as parent:
                h=parent['SCI'] if 'SCI' in parent else parent[0]
                for key in ('FILTER','MJD-OBS','TIMESYS','EXPTIME'):
                    if key in h.header or key in parent[0].header:header[key]=h.header.get(key,parent[0].header.get(key))
        result = fits.HDUList([fits.PrimaryHDU(header=header)])
        mask = np.zeros(stamp.shape, dtype=bool)
        for name, (arr, unit) in planes.items():
            values = np.array(arr[slices], copy=True)
            if values.dtype.kind=='f' and values.dtype.itemsize==2:
                values=values.astype('float32')  # FITS has no half-precision BITPIX
            if values.dtype.kind == 'b':
                values = values.astype('uint8')
            h = header.copy()
            if unit:
                h['BUNIT'] = unit
            if name!='BADMASK':result.append(fits.ImageHDU(values, h, name=name))
            if name in ('SCI', 'ERR'):
                mask |= ~np.isfinite(values)
            if name in ('DQ', 'DQ2', 'BADMASK', 'MASK'):
                mask |= values != 0
            if name in ('ERR', 'WHT', 'WEIGHT', 'NEXP', 'COVERAGE'):
                mask |= ~np.isfinite(values) | (values <= 0)
        result.append(fits.ImageHDU(mask.astype('uint8'), header, name='BADMASK'))
        return result


def preview(hdus, path, ellipse=None, grid=False):
    from matplotlib.figure import Figure
    w = WCS(hdus['SCI'].header)
    h = hdus[0].header
    center = position(h['TARGRA'], h['TARGDEC'])
    fig = Figure(figsize=(7, 6), layout='constrained')
    ax = fig.add_subplot(projection=w)
    im = ax.imshow(np.ma.array(hdus['SCI'].data, mask=hdus['BADMASK'].data), origin='lower', cmap='gray')
    fig.colorbar(im, ax=ax, label=hdus['SCI'].header.get('BUNIT', 'Unspecified unit'))
    ax.set_autoscale_on(False)
    ax.plot(*w.world_to_pixel(center), '+', color='orange')
    if grid:
        ax.coords.grid(color='cyan', alpha=.4)
    if ellipse:
        a, b, pa = ellipse
        if not np.isfinite(ellipse).all() or not a >= b > 0:
            raise ValueError('Expected finite major >= minor > 0 and PA')
        t = np.linspace(0, 2*np.pi, 241)
        north, east = a*np.cos(t), b*np.sin(t)
        curve = center.directional_offset_by(pa*u.deg + np.arctan2(east, north)*u.rad,
                                             np.hypot(east, north)*u.arcsec)
        ax.plot(*w.world_to_pixel(curve), color='orange')
    with Path(path).open('xb') as stream:
        fig.savefig(stream, format='png', dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path)
    p.add_argument('ra', type=float)
    p.add_argument('dec', type=float)
    p.add_argument('--size', type=int, default=101, help='Square width in pixels')
    p.add_argument('--tolerance', type=float, default=.01, help='Maximum WCS error in arcsec')
    p.add_argument('--out', type=Path, required=True, help='New FITS file')
    p.add_argument('--png', type=Path)
    p.add_argument('--grid', action='store_true')
    p.add_argument('--ellipse', nargs=3, type=float, metavar=('A_ARCSEC', 'B_ARCSEC', 'PA_DEG'))
    a = p.parse_args(argv)
    if (a.grid or a.ellipse) and not a.png:
        p.error('Overlay options require --png')
    try:
        hdus = cutout(a.image, a.ra, a.dec, a.size, a.tolerance)
        if a.out.exists() or (a.png and (a.png.exists() or a.png == a.out)):
            raise ValueError('Use new, distinct output paths')
        if a.png:
            preview(hdus, a.png, a.ellipse, a.grid)
        import os
        with open(a.out, 'wb', opener=lambda name, flags: os.open(name, flags | os.O_EXCL, 0o666)) as stream:
            hdus.writeto(stream, checksum=True)
        print(a.out, hdus['SCI'].shape, hdus[0].header['WCSMODE'], hdus[0].header['WCSERR'], 'arcsec')
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
