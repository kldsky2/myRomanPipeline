"""Exclusive RomanISim ASDF publication and offline engineering checks."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from astropy.table import Table


def save_ris(model, extras, path, version):
    import asdf
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(path)
    node = getattr(model, '_instance', model)
    node['meta']['filename'] = path.name
    # Never silently drop an unserializable extension or replace the GWCS.
    extra = dict(extras, version=version)
    if 'wcs' not in extra and node['meta'].get('wcs') is not None:
        extra['wcs'] = node['meta']['wcs']
    with TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / path.name
        with asdf.AsdfFile({'roman': node, 'romanisim': extra}) as af:
            af.write_to(str(tmp))
        if not tmp.stat().st_size:
            raise ValueError('Empty ASDF')
        os.link(tmp, path)  # atomic, no replacement even in a race


def probe(directory, version):
    import asdf
    import roman_datamodels as rdm
    from roman_datamodels.datamodels import ImageModel
    with TemporaryDirectory(dir=directory) as work:
        node = ImageModel.create_fake_data(shape=(32, 32))._instance
        node.data[2, 4] = 12.5
        path = Path(work) / 'probe.asdf'
        save_ris(node, {'wcs': node.meta.wcs, 'probe': True}, path, version)
        with rdm.open(str(path)) as im:
            if im.data.shape != (32, 32) or im.data[2, 4] != 12.5:
                raise ValueError('WfiImage round trip failed')
        with asdf.open(path) as af:
            if not af['romanisim']['probe'] or not callable(af['romanisim']['wcs']):
                raise ValueError('ASDF extras round trip failed')


def ids(table):
    col = table['source_id']
    if col.ndim != 1 or np.ma.getmaskarray(col).any() or col.dtype.kind not in 'iuUS':
        raise ValueError('Expected unmasked integer or string source_id')
    keys = [str(x).strip() for x in col]
    if not keys or not all(keys) or len(set(keys)) != len(keys):
        raise ValueError('Empty or duplicate source_id')
    return keys


def validate(im, scene, truth, sca, band, level=2):
    instr = im.meta.instrument
    if str(instr.detector) != f'WFI{sca:02d}' or str(instr.optical_element) != band:
        raise ValueError('Unexpected SCA or band')
    if level != 2:
        raise ValueError('L1 saved; L2 SCI/ERR/DQ verification unavailable')
    h, w = im.data.shape
    if im.err.shape != (h, w) or im.dq.shape != (h, w):
        raise ValueError('Inconsistent SCI/ERR/DQ shapes')
    keys = ids(scene)
    index = dict(zip(ids(truth), range(len(truth))))
    if set(keys) != set(index):
        raise ValueError(f'Truth ID coverage: missing={len(set(keys)-index.keys())}, extra={len(index.keys()-set(keys))}')
    for name in ('x', 'y', 'counts'):
        col = truth[name]
        if col.ndim != 1 or np.ma.getmaskarray(col).any() or not np.isfinite(col).all():
            raise ValueError('Masked or nonfinite truth '+name)
    rows = []
    for key, source in zip(keys, scene):
        t = truth[index[key]]
        x, y, counts = (float(t[k]) for k in ('x', 'y', 'counts'))
        u, v = map(float, im.meta.wcs.invert(float(source['ra']), float(source['dec'])))
        if not (0 <= x < w and 0 <= y < h and 0 <= u < w and 0 <= v < h and counts > 0):
            raise ValueError(f'{key}: invalid counts or off-detector truth/WCS')
        i, j = round(u), round(v)
        if not (5 <= i < w-5 and 5 <= j < h-5):
            raise ValueError(f'{key}: incomplete 11x11 window')
        cut = np.s_[j-5:j+6, i-5:i+6]
        sci, err, dq = im.data[cut], im.err[cut], im.dq[cut]
        delta = float(np.hypot(x-u, y-v))
        bad_sci = int((~np.isfinite(sci)).sum())
        bad_err = int((~np.isfinite(err) | (err <= 0)).sum())
        flagged = int(np.count_nonzero(dq))
        flagged2 = int(np.count_nonzero(im.dq2[cut])) if getattr(im,'dq2',None) is not None else 0
        good = sci[np.isfinite(sci)]
        rows.append(dict(source_id=key, x=x, y=y, counts=counts, wcs_x=u, wcs_y=v,
                         offset_pix=delta, center_dq=int(dq[5, 5]), bad_sci=bad_sci,
                         bad_err=bad_err, flagged=flagged, flagged2=flagged2, peak=float(good.max()) if good.size else None,
                         median=float(np.median(good)) if good.size else None,
                         hold=bool(delta > 1 or bad_sci or bad_err or flagged or flagged2)))
    return dict(status='HOLD' if any(r['hold'] for r in rows) else 'PASS',
                shape=[h, w], sources=rows, objects=len(keys))


def inspect_run(directory, config):
    import asdf
    import roman_datamodels as rdm
    path = directory / 'simulation.asdf'
    scene = Table.read(directory / 'scene.ecsv', format='ascii.ecsv')
    truth = Table.read(directory / 'truth.ecsv', format='ascii.ecsv')
    with asdf.open(path) as af:
        extra = af['romanisim']
        embedded = Table(np.asarray(extra['simcatobj']))
        if not extra['version'] or 'roman' not in af or extra.get('wcs') is None:
            raise ValueError('Incomplete ASDF structure')
        for name in ('source_id', 'x', 'y', 'counts'):
            if not np.array_equal(embedded[name], truth[name]):
                raise ValueError('ASDF/truth.ecsv mismatch: '+name)
    with rdm.open(str(path)) as im:
        return validate(im, scene, truth, int(config['sca']), config['band'].upper(), int(config['level']))