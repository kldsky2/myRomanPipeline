"""Measure isolated-source image moments and fit a single observed Sersic profile."""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.modeling import fitting, models
from astropy.nddata import Cutout2D
from astropy.stats import sigma_clipped_stats
from photutils.morphology import data_properties
import roman_coord as coord
from roman_difference import read_image, pixel


def analyze(data, err, center):
    y, x = np.indices(data.shape)
    radius = np.hypot(x-center[0], y-center[1])
    valid = np.isfinite(data)
    outer = radius >= min(data.shape)*0.4
    if np.count_nonzero(valid & outer) < 20 or np.count_nonzero(valid & ~outer) < 20:
        raise ValueError('Insufficient source or sky coverage')
    _, sky, noise = sigma_clipped_stats(data[valid & outer])
    z = data-sky
    support = valid & ~outer & (z > 2*noise)
    if support.sum() < 8:
        raise ValueError('Source not resolved above background threshold')
    prop = data_properties(np.where(support, z, 0), mask=~support)
    cx, cy = prop.centroid
    major, minor = prop.semimajor_sigma.value, prop.semiminor_sigma.value
    theta = prop.orientation.to_value('rad')
    if not np.all(np.isfinite([cx, cy, major, minor, theta])) or minor <= 0:
        raise ValueError('Invalid moments')
    n = min(data.shape)
    moments = dict(x=cx, y=cy, major_sigma_px=major, minor_sigma_px=minor,
                   ellipticity=1-minor/major, theta_rad=theta, pixels=int(support.sum()))
    model = models.Sersic2D(amplitude=np.median(z[support]), r_eff=major, n=1.,
                            x_0=cx, y_0=cy, ellip=min(0.94, 1-minor/major), theta=theta,
                            bounds={'amplitude': (0, None), 'r_eff': (0.25, n/2), 'n': (0.3, 8),
                                    'x_0': (0, n-1), 'y_0': (0, n-1), 'ellip': (0, 0.95)})
    fitter = fitting.TRFLSQFitter()
    result = fitter(model, x[valid], y[valid], z[valid], maxiter=500,
                    weights=None if err is None else 1/err[valid])
    if not fitter.fit_info.success or not np.all(np.isfinite(result.parameters)):
        raise ValueError('Sersic fit failed: '+str(fitter.fit_info.message))
    profile = result(x, y)
    residual = z - profile
    metrics = dict(sky=sky, sky_rms=noise, valid=int(valid.sum()), weighted=err is not None,
                   moments=moments, sersic=dict(zip(result.param_names, result.parameters)),
                   active_bounds=[k for k, v in zip(result.param_names, fitter.fit_info.active_mask) if v],
                   residual_rms=np.sqrt(np.mean(residual[valid]**2)))
    return metrics, profile, residual


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ra', type=coord.coordinate_float)
    p.add_argument('dec', type=coord.coordinate_float)
    p.add_argument('--image', required=True)
    p.add_argument('--size', type=int, default=51, help='Odd width in pixels')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.size < 11 or a.size % 2 != 1:
        p.error('Use an odd size >= 11')
    data, h, w, err = read_image(a.image)
    xy = pixel(w, data.shape, a.ra, a.dec)
    cut = Cutout2D(data, xy, a.size, wcs=w, mode='strict')
    metrics, profile, residual = analyze(cut.data, None if err is None else err[cut.slices_original],
                                         cut.to_cutout_position(xy))
    fit = metrics['sersic']
    sky = cut.wcs.pixel_to_world(fit['x_0'], fit['y_0']).icrs
    metrics.update(input=str(Path(a.image).resolve()), target_deg=[a.ra, a.dec], size=a.size,
                   origin_xy=list(map(int, cut.origin_original)), unit=h['BUNIT'], filter=h.get('FILTER'),
                   fitted_icrs_deg=[sky.ra.deg, sky.dec.deg])
    report = json.dumps(metrics, indent=2, allow_nan=False)
    header = cut.wcs.to_header()
    header['BUNIT'] = h['BUNIT']
    if 'FILTER' in h:
        header['FILTER'] = h['FILTER']
    out = Path(a.out)
    out.mkdir(parents=True)
    source = cut.data - metrics['sky']
    fits.HDUList([fits.PrimaryHDU(source, header), fits.ImageHDU(profile, header, name='MODEL'),
                  fits.ImageHDU(residual, header, name='RESIDUAL'),
                  fits.ImageHDU((~np.isfinite(source)).astype('u1'), cut.wcs.to_header(), name='MASK')
                  ]).writeto(out/'shape.fits')
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 3.5), layout='constrained')
    lo, hi = np.nanpercentile(source, [1, 99.8])
    scale = np.nanpercentile(abs(residual), 99.8) or 1
    for ax, plane, title in zip(fig.subplots(1, 3), (source, profile, residual), ('Data - sky', 'Sersic', 'Residual')):
        opt = dict(cmap='RdBu_r', vmin=-scale, vmax=scale) if plane is residual else dict(vmin=lo, vmax=hi)
        im = ax.imshow(plane, origin='lower', **opt)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.65)
    fig.suptitle(h['BUNIT'])
    fig.savefig(out/'shape.png')
    (out/'shape.json').write_text(report)


if __name__ == '__main__':
    main()