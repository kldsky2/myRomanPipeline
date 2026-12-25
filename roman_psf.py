"""Generate local STPSF field samples or diagnose isolated reference stars."""
import argparse
import os
from pathlib import Path
from roman_detector import offline, report
from roman_forced import conversions, settings, setup, positions, measure


def generate(a):
    import numpy as np
    if a.grid is not None:
        if not 2 <= a.grid <= 9:
            raise ValueError('Grid side must be 2..9')
        axis = np.linspace(0, 4087, a.grid)
        points = [(x, y) for y in axis for x in axis]
    else:
        points = [tuple(a.point)]
    if not all(0 <= x <= 4087 and 0 <= y <= 4087 for x, y in points):
        raise ValueError('Field outside 0..4087')
    if not (a.size >= 5 and a.size % 2 and a.oversample >= 1 and a.nlambda >= 1):
        raise ValueError('Use odd size >=5 and positive sampling')
    root = Path(a.data).resolve(strict=True)
    if not (root/'version.txt').is_file():
        raise ValueError('Missing STPSF data version.txt; no automatic installation')
    os.environ['STPSF_PATH'] = str(root)
    import stpsf
    from astropy.io import fits
    wfi = stpsf.roman.WFI()
    wfi.detector = a.detector
    wfi.filter = a.filter
    opts={}
    if a.spectral_type:
        opts['source']=stpsf.specFromSpectralType(a.spectral_type,catalog='phoenix')
    elif a.micron is not None:
        if not 0<a.micron<np.inf:raise ValueError('Use a positive wavelength in microns')
        opts['monochromatic']=a.micron*1e-6
    dest = Path(a.out)
    dest.mkdir()
    rows = []
    for i, (x, y) in enumerate(points):
        wfi.detector_position = (x, y)
        hdus = wfi.calc_psf(fov_pixels=a.size, oversample=a.oversample, nlambda=a.nlambda, display=False, **opts)
        path = dest/f'psf_{i:03d}.fits'
        hdus.writeto(path, checksum=True)
        with fits.open(path, checksum=True) as saved:
            k = np.asarray(saved['DET_SAMP'].data, float)
            if k.shape != (a.size, a.size) or not np.isfinite(k).all() or k.sum() <= 0:
                raise ValueError('Invalid DET_SAMP')
            unit = k/k.sum()
            if not i:
                first = unit.copy()
            rows.append(dict(file=path.name, x=x, y=y, sum=k.sum(), peak=k.max(), l1_vs_first=abs(unit-first).sum()))
    from matplotlib.figure import Figure
    from matplotlib.colors import LogNorm
    planes=np.stack([fits.getdata(dest/r['file'],extname='DET_SAMP')/r['sum'] for r in rows])
    side=a.grid or 1
    for tag,data in [('grid',planes),('delta',planes-first)]:
        fig=Figure(figsize=(max(4,side*1.85),max(4,side*1.85)),layout='constrained')
        axes=fig.subplots(side,side,squeeze=False);lim=np.max(np.abs(data)) or 1
        for j,(r,plane) in enumerate(zip(rows,data)):
            ax=axes[side-1-j//side,j%side]
            opt=dict(cmap='RdBu_r',vmin=-lim,vmax=lim) if tag=='delta' else dict(norm=LogNorm(lim*1e-5,lim))
            artist=ax.imshow(plane,origin='lower',**opt);ax.set(xticks=[],yticks=[],title=f"{r['x']:.1f}, {r['y']:.1f}")
        fig.colorbar(artist,ax=axes.ravel().tolist(),label='Fraction per pixel' if tag=='grid' else 'Difference from first field')
        fig.savefig(dest/(tag+'.pdf'))
    report(dest/'grid.json' , dict(options=vars(a), data_version=(root/'version.txt').read_text().strip(), rows=rows))


def discover(planes, a):
    from photutils.detection import DAOStarFinder
    from astropy.stats import sigma_clipped_stats
    import numpy as np
    d, e, bad = planes
    _, med, std = sigma_clipped_stats(d, mask=bad)
    if not (0 < std < np.inf and a.fwhm > 0):
        raise ValueError('Invalid background scatter or FWHM')
    stars = DAOStarFinder(threshold=a.sigma*std, fwhm=a.fwhm)(np.where(bad, 0., d-med), mask=bad)
    if stars is None:
        return []
    x, y = ('x_centroid', 'y_centroid') if 'x_centroid' in stars.colnames else ('xcentroid', 'ycentroid')
    return [(str(r['id']), float(r[x]), float(r[y])) for r in stars]


def references(a):
    import numpy as np
    from scipy.spatial import cKDTree
    if not a.psf or not 0 < a.isolation < np.inf:
        raise ValueError('Supply --psf and positive isolation')
    planes, info, model = setup(a)
    pts = discover(planes, a) if a.catalog == '-' else positions(a.catalog, a.image)
    xy = np.array([(x, y) for i, x, y in pts])
    distances = cKDTree(xy).query(xy, k=2)[0][:, 1] if pts else []
    rows = []
    for (i, x, y), dist, scale in zip(pts, distances, conversions(a,info,pts)):
        r = measure(planes, x, y, model, scale, a)
        r.update(id=i, x=x, y=y, jy_per_unit=scale, phase_x=x%1, phase_y=y%1, isolated=bool(dist >= a.isolation))
        r['reference'] = r['status'] == 'OK' and r['isolated'] and r['psf']['above']
        if r['reference']:
            r.update(brightness=r['psf']['flux'], core_fraction=r['core_residual']/r['psf']['flux'])
        rows.append(r)
    refs = [r for r in rows if r['reference']]
    trends = {}
    for key in ('x', 'y', 'phase_x', 'phase_y', 'brightness'):
        ordered = sorted(refs, key=lambda r: r[key])
        trends[key] = []
        if ordered:
            for group in np.array_split(ordered, min(4, len(ordered))):
                trends[key].append(dict(n=len(group), low=group[0][key], high=group[-1][key],
                                        median_core_fraction=np.median([r['core_fraction'] for r in group]),
                                        median_chi2_red=np.median([r['chi2_red'] for r in group])))
    info.update(rows=rows, references=[r['id'] for r in refs], residual_trends=trends)
    report(a.out, info)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    g = sub.add_parser('generate', help='STPSF single field or grid')
    g.add_argument('--data', required=True, help='Existing STPSF data root')
    g.add_argument('--filter', required=True, choices='F062 F087 F106 F129 F146 F158 F184 F213'.split())
    g.add_argument('--detector', required=True, choices=[f'WFI{i:02d}' for i in range(1, 19)])
    loc = g.add_mutually_exclusive_group(required=True)
    loc.add_argument('--point', nargs=2, type=float, metavar=('X', 'Y'))
    loc.add_argument('--grid', type=int, help='Square grid side length')
    g.add_argument('--size', type=int, default=33)
    g.add_argument('--oversample', type=int, default=4)
    spectrum=g.add_mutually_exclusive_group()
    spectrum.add_argument('--micron',type=float)
    spectrum.add_argument('--spectral-type',help='PHOENIX spectral type, requires a local library')
    g.add_argument('--nlambda', type=int, default=5)
    g.add_argument('--out', required=True, help='New output directory')
    r = sub.add_parser('refs', help='Use CSV or - for DAOStarFinder', description='Use catalog - for DAOStarFinder; requires --psf.')
    settings(r)
    r.add_argument('--isolation', type=float, default=12., help='Minimum separation in pixels')
    r.add_argument('--fwhm', type=float, default=2., help='DAO detection FWHM in pixels')
    a = p.parse_args(argv)
    offline()
    (generate if a.mode == 'generate' else references)(a)


if __name__ == '__main__':
    main()