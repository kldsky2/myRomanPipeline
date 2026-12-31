"""Forced difference photometry on registered, photometrically matched FITS stamps."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS, WCSCOMPARE_ANCILLARY
from photutils.aperture import CircularAperture
from scipy.ndimage import shift
from scipy.signal import fftconvolve
import roman_coord as coord


def read_image(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with Path(path).open('rb') as stream, fits.open(stream, memmap=False) as hd:
        sci = hd['SCI'] if 'SCI' in hd else hd[0]
        header = sci.header.copy()
        for key in ('FILTER', 'BUNIT', 'MJD-OBS', 'TIMESYS'):
            if key not in header and key in hd[0].header:
                header[key] = hd[0].header[key]
        data = np.array(sci.data, float)
        if data.ndim != 2 or not str(header.get('BUNIT', '')).strip():
            raise ValueError('Need a 2-D image with BUNIT')
        err = None
        for key in ('DQ', 'DQ2', 'MASK', 'BADMASK', 'WEIGHT', 'NEXP', 'COVERAGE', 'ERR'):
            if key not in hd:
                continue
            plane = np.asarray(hd[key].data, float)
            if plane.shape != data.shape:
                raise ValueError(f'{key} shape mismatch')
            data[~np.isfinite(plane) | ((plane != 0) if key in ('DQ', 'DQ2', 'MASK', 'BADMASK') else (plane <= 0))] = np.nan
            if key == 'ERR':
                if hd[key].header.get('BUNIT', header['BUNIT']) != header['BUNIT']:
                    raise ValueError('ERR unit mismatch')
                err = plane
        w = WCS(header)
        if not w.is_celestial or w.pixel_n_dim != 2 or w.has_distortion:
            raise ValueError('Need undistorted 2-D celestial WCS')
        return data, header, w, err


def pixel(w, shape, ra, dec):
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError('Invalid ICRS degrees')
    x, y = map(float, w.world_to_pixel(SkyCoord(ra, dec, unit='deg')))
    if not (0 <= x <= shape[1]-1 and 0 <= y <= shape[0]-1):
        raise ValueError('Target outside image')
    return x, y


def kernel(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with Path(path).open('rb') as stream, fits.open(stream, memmap=False) as hd:
        k = np.array((hd['SCI'] if 'SCI' in hd else hd[0]).data, float)
    if (k.ndim != 2 or any(n % 2 == 0 for n in k.shape) or not np.isfinite(k).all()
            or not np.isfinite(k.sum()) or k.sum() <= 0):
        raise ValueError('Expected odd, finite, positive-sum PSF stamp')
    return k / k.sum()


def convolve(data, k):
    good = np.isfinite(data)
    result = fftconvolve(np.where(good, data, 0), k, mode='same')
    coverage = fftconvolve(good.astype(float), np.ones(k.shape), mode='same')
    result[coverage < k.size - 0.5] = np.nan
    return result


def template(k, shape, x, y):
    ny, nx = shape
    j, i = round(y), round(x)
    h, w = np.array(k.shape)//2
    if i-w < 0 or j-h < 0 or i+w >= nx or j+h >= ny:
        raise ValueError('PSF exceeds image at target')
    t = np.zeros(shape)
    t[j-h:j+h+1, i-w:i+w+1] = k
    t = shift(t, (y-j, x-i), order=1)
    return t / t.sum()


def uncertainty(weights, errors, kernels):
    if any(e is None for e in errors):
        return None
    # Pull the linear estimator back to independent input pixels.
    variance = 0.
    for e, k in zip(errors, kernels):
        back = fftconvolve(weights, k[::-1, ::-1], mode='same')
        variance += np.sum((back * np.where(np.isfinite(e), e, 0))**2)
    return float(np.sqrt(variance))


def measure(d, x, y, radius, psf, errors, kernels):
    yy, xx = np.indices(d.shape)
    r = np.hypot(xx-x, yy-y)
    sky = d[(r >= 2*radius) & (r <= 3*radius) & np.isfinite(d)]
    ap = CircularAperture((x, y), radius)
    weights = ap.to_mask(method='exact').to_image(d.shape)
    if len(sky) < 10 or not np.isclose(weights.sum(), ap.area) or not np.isfinite(d[weights > 0]).all():
        raise ValueError('Insufficient valid sky or incomplete aperture')
    _, bg, rms = sigma_clipped_stats(sky)
    z = np.where(np.isfinite(d), d-bg, 0)
    row = dict(background=bg, sky_rms=rms, aperture_sum=(weights*z).sum(),
               aperture_err=uncertainty(weights, errors, kernels), psf_sum=None, psf_err=None,
               fit_rms=None, valid_pixels=int(np.isfinite(d).sum()))
    residual = None
    if psf is not None:
        t = template(psf, d.shape, x, y)
        use = (r <= 2*radius) & np.isfinite(d)
        p = t[use] - t[use].mean()
        if p@p <= 0 or len(p) < 5:
            raise ValueError('Degenerate PSF fit')
        weights = np.zeros_like(d)
        weights[use] = p / (p@p)
        flux = np.sum(weights*z)
        residual = d - flux*t
        residual -= residual[use].mean()
        row.update(psf_sum=flux, psf_err=uncertainty(weights, errors, kernels),
                   fit_rms=np.sqrt(np.mean(residual[use]**2)))
    return row, residual


def plot(out, rows, x, y, animate, unit):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image
    frames = []
    time = [row['mjd'] if row['mjd'] is not None else row['index'] for row in rows]
    scale = max(row['display_limit'] for row in rows) or 1.
    for i, row in enumerate(rows):
        fig = Figure(figsize=(10, 3.4), layout='constrained')
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(1, 3)
        with fits.open(out/row['file']) as hd:
            for ax, hdu, title in zip(axes, [hd['MATCHED'], hd[0]], ['Science', 'Science - reference']):
                opt = dict(cmap='RdBu_r', vmin=-scale, vmax=scale) if hdu is hd[0] else dict(cmap='gray')
                ax.imshow(hdu.data, origin='lower', **opt)
                ax.plot(x, y, 'o', mec='orange', mfc='none')
                ax.set_title(f'{title} #{i+1}')
        ax = axes[-1]
        for key in ('aperture', 'psf'):
            if row[key+'_sum'] is not None:
                ax.plot(time, [v[key+'_sum'] for v in rows], 'o-', label=key)
        ax.axvline(time[i], color='orange')
        ax.set(xlabel='MJD' if row['mjd'] is not None else 'Epoch index', ylabel=f'Pixel sum [{unit}]')
        ax.legend()
        canvas.print_png(str(out/f'epoch_{i+1:04}.png'))
        if animate:
            frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('P', palette=Image.Palette.ADAPTIVE))
    if animate:
        frames[0].save(out/'series.gif', save_all=True, append_images=frames[1:], duration=700, loop=0)


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ('build', 'detect', 'atlas', 'search'):
        from roman_dia import main as dia_main
        return dia_main(argv)
    p = argparse.ArgumentParser(description=__doc__, epilog='SFFT: difference search --pair A B --full-frame --out NEW (no coordinates) or search RA DEC for a stamp. See search -h, atlas -h and DIA.md.')
    p.add_argument('ra', type=coord.coordinate_float)
    p.add_argument('dec', type=coord.coordinate_float)
    p.add_argument('--reference', required=True)
    p.add_argument('--epochs', nargs='+', required=True)
    p.add_argument('--reference-psf')
    p.add_argument('--epoch-psfs', nargs='+')
    p.add_argument('--fwhm', type=float, help='Already matched Gaussian PSF FWHM in pixels')
    p.add_argument('--radius', type=float, default=3., help='Aperture radius in pixels')
    p.add_argument('--animate', action='store_true')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    cross = bool(a.reference_psf)
    if cross != bool(a.epoch_psfs) or (cross and (len(a.epochs) != len(a.epoch_psfs) or a.fwhm is not None)):
        p.error('Supply both measured PSF sides, one per image, without --fwhm')
    if len({Path(v).resolve() for v in [a.reference]+a.epochs}) != len(a.epochs)+1:
        p.error('Use distinct input images')
    if not np.isfinite(a.radius) or a.radius <= 0:
        p.error('Invalid aperture radius')
    ref, rh, rw, re = read_image(a.reference)
    x, y = pixel(rw, ref.shape, a.ra, a.dec)
    if not str(rh.get('FILTER', '')).strip():
        raise ValueError('Missing FILTER')
    kr = kernel(a.reference_psf) if cross else np.ones((1, 1))
    psf = None
    if a.fwhm is not None:
        if not 0 < a.fwhm <= min(ref.shape)/4:
            p.error('Invalid Gaussian FWHM')
        from astropy.convolution import Gaussian2DKernel
        psf = Gaussian2DKernel(a.fwhm/2.354820045).array
    rows = []
    out = Path(a.out)
    for i, path in enumerate(a.epochs):
        img, h, w, err = read_image(path)
        if (img.shape != ref.shape or h.get('FILTER') != rh['FILTER'] or h['BUNIT'] != rh['BUNIT']
                or w.wcs.radesys != rw.wcs.radesys or not np.array_equal(w.wcs.equinox, rw.wcs.equinox, equal_nan=True)
                or not w.wcs.compare(rw.wcs, WCSCOMPARE_ANCILLARY)):
            raise ValueError(f'Grid, FILTER or BUNIT mismatch: {path}')
        ke = kernel(a.epoch_psfs[i]) if cross else kr
        if cross:
            psf = fftconvolve(ke, kr)
            science, reference = convolve(img, kr), convolve(ref, ke)
        else:
            science, reference = img, ref
        diff = science - reference
        row, residual = measure(diff, x, y, a.radius, psf, (err, re), (kr, ke))
        mjd = float(h['MJD-OBS']) if 'MJD-OBS' in h else None
        if mjd is not None and not np.isfinite(mjd):
            raise ValueError('Invalid MJD-OBS')
        row.update(index=i+1, input=str(Path(path).resolve()), mjd=mjd, timesys=h.get('TIMESYS', ''),
                   file=f'diff_{i+1:04}.fits', display_limit=float(np.nanpercentile(abs(diff), 99.9)))
        rows.append(row)
        header = w.to_header()
        for key in ('FILTER', 'BUNIT', 'MJD-OBS', 'TIMESYS'):
            if key in h:
                header[key] = h[key]
        planes = [fits.PrimaryHDU(diff, header), fits.ImageHDU(science, header, name='MATCHED'),
                  fits.ImageHDU(reference, header, name='REFERENCE'),
                  fits.ImageHDU((~np.isfinite(diff)).astype('u1'), w.to_header(), name='MASK')]
        if residual is not None:
            planes.append(fits.ImageHDU(residual, header, name='RESIDUAL'))
        if i == 0:
            out.mkdir(parents=True)
        fits.HDUList(planes).writeto(out/row['file'])
    with (out/'series.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    use_time = all(v['mjd'] is not None for v in rows) and len({v['timesys'] for v in rows}) == 1
    plot(out, rows if use_time else [dict(v, mjd=None) for v in rows], x, y, a.animate, rh['BUNIT'])
    (out/'run.json').write_text(json.dumps(dict(args=vars(a), cwd=str(Path.cwd()), x=x, y=y,
                                               filter=rh['FILTER'], unit=rh['BUNIT'], time_axis='MJD' if use_time else 'index'), indent=2))


if __name__ == '__main__':
    main()