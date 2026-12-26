"""Fixed pixel photometry with Photutils ImagePSF and exact circular apertures."""
import argparse
import csv
from pathlib import Path
from roman_detector import local, offline, report


def positions(path, image=None):
    import numpy as np
    with local(path).open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if rows and {'ra','dec'} <= rows[0].keys():
        if not image or Path(image).suffix=='.npz' or {'x','y'} & rows[0].keys():
            raise ValueError('Use either id,x,y or id,ra,dec (WFI L2 only)')
        import roman_datamodels as rdm
        import roman_coord as coord
        with rdm.open(str(local(image))) as dm:
            pts=[]
            for r in rows:
                ra,dec=coord.validate(r['ra'],r['dec'])
                x,y=dm.meta.wcs.invert(ra,dec,with_bounding_box=False)
                pts.append((r['id'],float(x),float(y)))
    else:
        pts = [(r['id'], float(r['x']), float(r['y'])) for r in rows]
    if not pts or len({i for i, x, y in pts if i}) != len(pts) or not all(np.isfinite([x, y]).all() for i, x, y in pts):
        raise ValueError('Need unique nonempty id and finite x,y')
    return pts


def frame(path):
    import numpy as np
    path = local(path)
    info = dict(input=str(path), fixture=path.suffix == '.npz')
    if info['fixture']:
        with np.load(path, allow_pickle=False) as t:
            d, e, q = [t[k] for k in ('data', 'err', 'dq')]
            q2 = t.get('dq2')
            scale = float(t['jy_per_unit']) if 'jy_per_unit' in t else None
    else:
        import roman_datamodels as rdm
        from roman_l2 import units
        with rdm.open(str(path)) as dm:
            m = dm.meta
            if not (type(dm).__name__ == 'ImageModel' and m.product_type.lower() == 'l2' and
                    m.instrument.name == 'WFI' and m.exposure.type == 'WFI_IMAGE'):
                raise ValueError('Need WFI imaging L2 ImageModel')
            units(dm, info)
            for k in ('dq_init', 'saturation', 'linearity', 'dark', 'ramp_fit', 'flat_field', 'photom'):
                if m.cal_step.get(k) != 'COMPLETE':
                    raise ValueError('Incomplete step: '+k)
            info.update(detector=str(m.instrument.detector), band=str(m.instrument.optical_element),
                        context=str(m.ref_file.get('crds', {}).get('context')))
            d, e, q = [np.array(getattr(dm, k), copy=True) for k in ('data', 'err', 'dq')]
            q2 = None if getattr(dm, 'dq2', None) is None else np.array(dm.dq2, copy=True)
            area = float(m.photometry.pixel_area)
            if not 0 < area < 1:
                raise ValueError('Invalid nominal solid angle')
            scale = area*1e6
            if info['flux_step'] == 'INCOMPLETE':
                scale *= float(m.photometry.conversion_megajanskys)
    if scale is not None and not (np.isfinite(scale) and scale > 0):
        raise ValueError('Invalid Jy conversion')
    if d.ndim != 2 or e.shape != d.shape or any(a.shape != d.shape or a.dtype.kind != 'u' for a in (q, q2) if a is not None):
        raise ValueError('Invalid image planes')
    bad = (q != 0) | ~np.isfinite(d) | ~np.isfinite(e) | (e <= 0)
    if q2 is not None:
        bad |= q2 != 0
    info.update(jy_per_unit=scale, masked=int(bad.sum()), dq2=q2 is not None)
    return (d, e, bad), info


def kernel(path, info, ext='DET_SAMP'):
    import numpy as np
    from photutils.psf import ImagePSF
    path = local(path)
    if path.suffix == '.npy':
        k = np.load(path, allow_pickle=False)
    else:
        from astropy.io import fits
        with fits.open(path) as hdus:
            h = hdus[ext]
            for key, label in [('FILTER', 'band'), ('DETECTOR', 'detector')]:
                value = h.header.get(key, hdus[0].header.get(key))
                if value and label in info and value != info[label]:
                    raise ValueError('PSF mismatch: '+key)
            k = h.data.copy()
    k = np.asarray(k, dtype=float)
    if k.ndim != 2 or min(k.shape) < 5 or any(n % 2 == 0 for n in k.shape) or not np.isfinite(k).all() or k.sum() <= 0:
        raise ValueError('Need odd centered detector-sampled PSF with positive sum')
    return ImagePSF(k/k.sum(), oversampling=1, fill_value=0.)


def settings(p):
    p.add_argument('image', help='WFI imaging L2 ASDF or engineering NPZ')
    p.add_argument('--fixture', action='store_true', help='Label synthetic ASDF input as engineering only')
    p.add_argument('catalog', help='CSV: id,x,y (zero-based) or id,ra,dec (ICRS degrees, local L2)')
    p.add_argument('--psf', help='Centered odd NPY or STPSF FITS')
    p.add_argument('--ext', choices=['DET_SAMP', 'DET_DIST'], default='DET_SAMP')
    p.add_argument('--psf-ee', type=float, help='Fraction of total in PSF stamp')
    p.add_argument('--ee', type=float, help='Effective aperture fraction of total')
    p.add_argument('--radius', type=float, default=3.)
    p.add_argument('--fit', type=int, default=3, help='Fit box half width')
    p.add_argument('--sky', nargs=2, type=float, default=[8., 12.], metavar=('INNER', 'OUTER'))
    p.add_argument('--sigma', type=float, default=5., help='S/N threshold')
    p.add_argument('--limits', action='store_true', help='Assert noise validated; enable conditional limits')
    p.add_argument('--out', required=True, help='New JSON file')


def setup(a):
    import numpy as np
    if not np.isfinite([*a.sky, a.radius, a.sigma]).all() or not (0 < a.radius and 1 <= a.fit and a.sigma > 0 and max(a.radius+1, a.fit*2**.5) < a.sky[0] < a.sky[1]):
        raise ValueError('Invalid or overlapping radii, fit box or threshold')
    if any(v is not None and not 0 < v <= 1 for v in (a.ee, a.psf_ee)) or (a.psf_ee and not a.psf):
        raise ValueError('EE must be in (0,1] with matching method')
    planes, info = frame(a.image)
    info['fixture'] = info['fixture'] or a.fixture
    info['options'] = vars(a)
    return planes, info, kernel(a.psf, info, a.ext) if a.psf else None


def conversions(a, info, pts):
    """Local tangent-plane Jacobian at each requested point, not nominal pixel area."""
    import numpy as np
    if info['fixture']:
        return [info['jy_per_unit']]*len(pts)
    import roman_datamodels as rdm
    from astropy.coordinates import SkyCoord
    nominal=info.pop('jy_per_unit');info['nominal_jy_per_unit']=nominal
    info['scale_basis']='Local GWCS Jacobian at source center; constant across stamp'
    if not pts:return []
    with rdm.open(str(local(a.image))) as im:
        x,y=np.array([(x,y) for _,x,y in pts]).T
        def sky(x,y):return SkyCoord(*im.meta.wcs(x,y,with_bounding_box=False),unit='deg')
        ref=sky(x,y)
        def vector(dx,dy):return np.array([t.rad for t in ref.spherical_offsets_to(sky(x+dx,y+dy))])
        ax,ay=vector(.5,0)-vector(-.5,0);bx,by=vector(0,.5)-vector(0,-.5)
        area=abs(ax*by-ay*bx)
        valid=np.isfinite(area)&(area>0)&(x>=0)&(y>=0)&(x<im.data.shape[1])&(y<im.data.shape[0])
        scale=area*(nominal/float(im.meta.photometry.pixel_area))
        return [float(v) if ok else None for v,ok in zip(scale,valid)]


def quantities(flux, err, fraction, scale, a):
    import numpy as np
    if not np.isfinite([flux, err]).all() or err <= 0:
        raise ValueError('Invalid flux or uncertainty')
    from astropy import units as u
    snr = flux/err
    row = dict(flux=flux, err=err, snr=snr, above=bool(snr >= a.sigma))
    if fraction is not None:
        row.update(total=flux/fraction, total_err=err/fraction)
        if scale:
            f, s = flux*scale/fraction, err*scale/fraction
            row.update(jy=f, jy_err=s)
            if f > 0:
                row.update(ab=(f*u.Jy).to_value(u.ABmag), ab_err=2.5/np.log(10)*s/f)
            if a.limits and not row['above']:
                upper = max(f, 0.)+a.sigma*s
                row.update(upper_jy=upper, lower_ab=(upper*u.Jy).to_value(u.ABmag))
    return row


def measure(planes, x, y, model, scale, a, inject=0., truth=None):
    import numpy as np
    from astropy.stats import sigma_clip
    from photutils.aperture import CircularAperture
    d, e, bad = planes
    h = int(np.ceil(a.sky[1]))+1
    ix, iy = int(np.floor(x+.5)), int(np.floor(y+.5))
    if ix-h < 0 or iy-h < 0 or ix+h >= d.shape[1] or iy+h >= d.shape[0]:
        return dict(status='EDGE')
    cut = np.s_[iy-h:iy+h+1, ix-h:ix+h+1]
    z, err, mask = d[cut].astype(float), e[cut].astype(float), bad[cut]
    yy, xx = np.mgrid[-h:h+1, -h:h+1]
    dx, dy = x-ix, y-iy
    r = np.hypot(xx-dx, yy-dy)
    if inject:
        stamp = truth.evaluate(xx, yy, 1., dx, dy)
        if stamp.sum() <= 0:
            raise ValueError('Invalid injection PSF')
        z += inject*stamp/stamp.sum()
    sky = (r >= a.sky[0]) & (r <= a.sky[1])
    good = sky & ~mask
    sample = sigma_clip(z[good], sigma=3, maxiters=5)
    if sample.count() < max(20, .7*sky.sum()):
        return dict(status='SKY')
    bg = float(np.median(sample.compressed()))
    bgerr = 1.253314*max(float(sample.std()), float(np.median(err[good])))/np.sqrt(sample.count())
    weights = CircularAperture((h+dx, h+dy), a.radius).to_mask(method='exact').to_image(z.shape)
    ap = weights > 0
    fit = (abs(xx) <= a.fit) & (abs(yy) <= a.fit)
    if np.any(mask & (ap | fit if model is not None else ap)):
        return dict(status='MASK')
    w = weights[ap]
    flux = w @ (z[ap]-bg)
    uncertainty = np.hypot(np.linalg.norm(w*err[ap]), bgerr*w.sum())
    out = dict(status='OK', sky=bg, sky_err=bgerr, nsky=int(sample.count()),
               aperture=quantities(flux, uncertainty, a.ee, scale, a))
    if model is not None:
        p = model.evaluate(xx[fit], yy[fit], 1., dx, dy)
        iv = err[fit]**-2
        norm = p @ (iv*p)
        if not norm > 0:
            return dict(status='PSF')
        coeff = p*iv/norm
        f = coeff @ (z[fit]-bg)
        s = np.hypot(norm**-.5, bgerr*coeff.sum())
        res = z[fit]-bg-f*p
        out['psf'] = quantities(f, s, a.psf_ee, scale, a)
        out.update(chi2_red=(iv @ res**2)/(p.size-1), residual_sum=res.sum(),
                   core_residual=res[r[fit] <= 1.5].sum(), rms=np.sqrt(np.mean(res**2)))
    return out


def official(a):
    import os,re
    from roman_detector import inventory
    if not a.cache or not re.fullmatch(r'roman_[0-9]+[.]pmap',a.context or ''):
        raise ValueError('Official mode requires --cache and --context')
    if not inventory({},a.cache,a.context)['mapping']['local']:raise ValueError('Missing local pmap')
    os.environ.update(CRDS_PATH=str(Path(a.cache).resolve()),CRDS_CONTEXT=a.context)
    from romancal.time_domain_catalog import TimeDomainCatalogStep
    import roman_datamodels as rdm
    from astropy.table import Table
    import roman_coord as coord
    image=local(a.image);catalog=local(a.catalog)
    with catalog.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    ids=[r['id'] for r in rows]
    if not ids or len(set(ids))!=len(ids) or not all(ids):raise ValueError('Need unique IDs')
    ra,dec=zip(*(coord.validate(r['ra'],r['dec']) for r in rows))
    root=Path(a.out).resolve();root.mkdir(parents=True)
    inp=root/'input.ecsv';Table(dict(id=range(1,len(ids)+1),ra=ra,dec=dec)).write(inp)
    with rdm.open(str(image)) as im:
        if type(im).__name__!='ImageModel' or im.meta.exposure.type!='WFI_IMAGE' or im.meta.product_type.lower()!='l2':
            raise ValueError('Expected a WFI L2 exposure')
        result=TimeDomainCatalogStep.call(im,forced_catalogs=[str(inp)],id_columns=['id'],output_dir=str(root),save_results=False)
        tab=result.source_catalog
        if not set(tab['id'])<=set(range(1,len(ids)+1)):raise ValueError('Unexpected source identity')
        tab.write(root/'official.ecsv',format='ascii.ecsv')
        report(root/'result.json',dict(context=a.context,input=str(image),input_ids=ids,
            returned_ids=[ids[int(i)-1] for i in tab['id']],rows=len(tab)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    settings(p)
    p.add_argument('--official',action='store_true',help='RomanCal TimeDomainCatalogStep: use id,ra,dec and a NEW --out directory')
    p.add_argument('--cache',help='Local CRDS cache (official mode)')
    p.add_argument('--context',help='Pinned CRDS pmap (official mode)')
    a = p.parse_args(argv)
    offline()
    if a.official:
        import sys
        args=sys.argv[1:] if argv is None else argv
        if any(v.split('=')[0] in ('--psf','--ext','--radius','--sky','--fit','--limits','--sigma','--ee','--psf-ee','--fixture') for v in args):
            p.error('Local measurement options cannot be used with --official')
        return official(a)
    if a.cache or a.context:p.error('CRDS options require --official')
    planes, info, model = setup(a)
    pts=positions(a.catalog,a.image)
    info['rows']=[dict(id=i,x=x,y=y,jy_per_unit=scale,**measure(planes,x,y,model,scale,a))
                  for (i,x,y),scale in zip(pts,conversions(a,info,pts))]
    report(a.out, info)


if __name__ == '__main__':
    main()