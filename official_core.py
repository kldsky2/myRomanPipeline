"""Resample Roman WFI L2 images by filter using ResampleStep, not the full MosaicPipeline."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def _validate_image(d, p):
    from astropy import units as u
    import numpy as np
    from roman_datamodels.datamodels import ImageModel
    from gwcs import WCS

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
    return dict(path=p, detector=det, band=band, flux=flux, unit=str(unit),
                     center_deg=[float(ra), float(dec)], dq2_present=hasattr(d, 'dq2'))


def _official_inputs(paths, scratch):
    import roman_datamodels as rdm
    from roman_l2 import NAME, archive_product

    if not paths or len({Path(p).name for p in paths}) != len(paths):
        raise ValueError('Missing or repeated input')
    rows, members = [], []
    for p in paths:
        with ExitStack() as stack:
            local = Path(p).is_absolute()
            if not local and not NAME.fullmatch(p):
                raise ValueError('Expected an absolute path or exact MAST L2 name')
            src = p if local else archive_product(p, stack)
            model = stack.enter_context(rdm.open(src))
            rows.append(_validate_image(model, p))
            # Disk-backed ModelLibrary needs reopenable paths, not open models.
            if not local:
                p = str(scratch / p)
                model.save(p)
            members.append(dict(expname=p, exptype='science'))
        del model, src
    if len({(r['band'], r['unit']) for r in rows}) != 1:
        raise ValueError('Mixed filters or inconsistent units')
    return {'products': [{'members': members}]}, rows


def _official_coverage(context, weight, n):
    import numpy as np
    ctx = np.asarray(context, dtype=np.uint32)
    if ctx.ndim == 2:
        ctx = ctx[None]
    if ctx.shape != ((n+31)//32, *weight.shape):
        raise ValueError('Unexpected Drizzle context dimensions')
    count = np.zeros(weight.shape, dtype=np.uint16 if n <= 65535 else np.uint32)
    used = np.zeros(n, dtype=bool)
    for start in range(0, len(weight), 256):
        sl = slice(start, start+256)
        if n % 32 and np.any(ctx[-1, sl] >> (n % 32)):
            raise ValueError('Drizzle context has unexpected input IDs')
        for i in range(n):
            mask = (ctx[i//32, sl] & np.uint32(1 << (i % 32))) != 0
            used[i] |= mask.any()
            count[sl] += mask
    if not used.all():
        raise ValueError(f'Input {np.argmin(used)} contributed no pixels')
    if not np.isfinite(weight).all() or np.any(weight < 0) or not np.array_equal(count > 0, weight > 0):
        raise ValueError('Invalid weight or context/weight disagreement')
    return count


def official_band(paths, work):
    """Roman ResampleStep only. Caller owns returned arrays/GWCS and product serialization."""
    import json
    from copy import deepcopy
    from importlib.metadata import version
    import numpy as np
    from gwcs import WCS
    from romancal.datamodels import ModelLibrary
    from romancal.resample.resample_step import ResampleStep

    if not work.is_dir() or any(work.iterdir()):
        raise ValueError('Expected an empty work directory')
    opts = dict(resample_on_skycell=False, in_memory=False, weight_type='ivm', kernel='square',
                pixfrac=1.0, fillval='NAN', good_bits='~DO_NOT_USE', pixmap_stepsize=1)
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(TemporaryDirectory(dir=work.resolve())))
        asn, rows = _official_inputs(paths, scratch)
        library = ModelLibrary(asn, on_disk=True, temp_directory=str(scratch))
        # Direct process avoids Step.call CRDS parameter lookup and run-time finalization.
        result = stack.enter_context(ResampleStep(**opts).process(library))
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
    hist = np.zeros(len(paths)+1, dtype=np.int64)
    for start in range(0, ny, 256):
        hist += np.bincount(nexp[start:start+256].ravel(), minlength=len(hist))
    meta = dict(unit=rows[0]['unit'], unit_basis='L2 cal_step.flux; no flux conversion',
                band=rows[0]['band'], inputs=rows, method='romancal.ResampleStep.process',
                options=opts, versions={k: version(k) for k in ('romancal','roman_datamodels','stcal','drizzle','gwcs')},
                shape=list(data.shape), coverage='Drizzle context input bits; not seconds',
                nexp_hist=hist.tolist(),
                weighted_nonfinite=bad, center_roundtrip_px=err, dq_policy='DQ only; no extra DQ2 mask')
    with (work/'official_meta.json').open('x', encoding='utf8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, allow_nan=False)
    return data, weight, nexp, wcs, meta

def write_fits(dest, data, weight, nexp, wcs, meta, ra, dec):
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    ny, nx = data.shape
    header = wcs.to_fits_sip(bounding_box=((-0.5, nx-0.5), (-0.5, ny-0.5)),
                             max_pix_error=0.001)
    x, y = np.meshgrid(np.linspace(0, nx-1, 9), np.linspace(0, ny-1, 9))
    u, v = WCS(header).all_world2pix(*wcs(x, y), 0)
    residual = float(np.max(np.hypot(u-x, v-y)))
    if not residual < 0.01:
        raise ValueError('FITS WCS disagrees with output GWCS')
    header['WCSERR'] = (residual, 'Max sampled FITS vs GWCS error [pixel]')
    header['FILTER'] = meta['band']
    header['NINPUT'] = len(meta['inputs'])
    header['TARG_RA'], header['TARG_DEC'] = ra, dec
    sci = fits.PrimaryHDU(data, header=header)
    sci.header['BUNIT'] = meta['unit']
    wt = fits.ImageHDU(weight, header=header, name='WEIGHT')
    wt.header['WHTTYPE'] = meta['options']['weight_type']
    count = fits.ImageHDU(nexp, header=header, name='NEXP')
    fits.HDUList([sci, wt, count]).writeto(dest, checksum=True)


def main():
    import gc
    from roman_l2 import select_inputs
    args, selected = select_inputs('official', __doc__)
    groups = {}
    for band, path, _ in selected:
        groups.setdefault(band, []).append(path)
    args.out.mkdir(parents=True, exist_ok=False)
    for band, paths in sorted(groups.items()):
        work = args.out / band
        work.mkdir()
        dest = args.out / (band + '.fits')
        write_fits(dest, *official_band(paths, work), args.ra, args.dec)
        print(dest, flush=True)
        gc.collect()


if __name__ == '__main__':
    main()