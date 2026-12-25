"""Offline Roman ramp, reference-array and CRDS inventory; optional local calibration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from importlib.metadata import version, PackageNotFoundError


def offline():
    def guard(event, args):
        if event in ('socket.connect', 'socket.sendto', 'socket.getaddrinfo'):
            raise PermissionError('Network disabled for local analysis')
    sys.addaudithook(guard)
    os.environ.update(CRDS_MODE='local', CRDS_READONLY_CACHE='1', CRDS_SERVER_URL='https://crds-serverless-mode.stsci.edu')


def packages():
    result = {}
    for key in ('numpy', 'asdf', 'roman_datamodels', 'astropy', 'photutils', 'crds', 'romancal', 'stpsf'):
        try:
            result[key] = version(key)
        except PackageNotFoundError:
            result[key] = None
    return result


def report(path, info):
    info['versions'] = packages()
    text = json.dumps(info, indent=2, allow_nan=False, default=lambda x: x.item())
    with Path(path).open('x', encoding='utf8') as f:
        print(text, file=f)
    print('Wrote', path)


def local(name):
    path = Path(name).resolve(strict=True)
    if not path.is_file():
        raise ValueError('Expected local file')
    return path


def stats(a):
    import numpy as np
    a = np.asarray(a)
    b = a[np.isfinite(a)]
    if np.iscomplexobj(b):
        b = abs(b)
    out = dict(shape=list(a.shape), dtype=str(a.dtype), finite=b.size, magnitude=np.iscomplexobj(a))
    if b.size:
        out.update(min=float(b.min()), max=float(b.max()), mean=float(b.mean(dtype=float)))
    return out


def flags(a):
    import numpy as np
    a = np.asarray(a)
    if a.dtype.kind != 'u':
        raise ValueError('DQ must be unsigned integer')
    union = int(np.bitwise_or.reduce(a.ravel(), initial=0))
    return {'nonzero': np.count_nonzero(a), 'bit_counts': {str(1 << i): np.count_nonzero(a & (1 << i)) for i in range(union.bit_length()) if union & (1 << i)}}


def ramp(tree, xy, threshold=None):
    import numpy as np
    d = tree['data']
    n, h, w = d.shape
    x, y = xy
    if not (0 <= x < w and 0 <= y < h and n):
        raise ValueError('Invalid ramp or pixel')
    result = dict(shape=list(d.shape), pixel=xy, planes=[], dq={}, first_saturation={})
    masks = {}
    for k in ('groupdq', 'resultantdq', 'pixeldq', 'dq', 'dq2'):
        if tree.get(k) is None:
            continue
        a = tree[k]
        if a.shape == (h, w):
            result['dq'][k] = dict(flags(a), pixel=int(a[y, x]))
        elif a.shape == d.shape:
            masks[k] = a
        else:
            raise ValueError('Inconsistent '+k)
    sources = [k for k in masks if k in ('groupdq', 'resultantdq')]
    if threshold is not None:
        threshold = np.broadcast_to(threshold, (h, w))
        if not np.isfinite(threshold).all() or np.any(threshold <= 0):
            raise ValueError('Invalid saturation threshold')
        sources.append('threshold')
    seen = {k: np.zeros((h, w), bool) for k in sources}
    for i in range(n):
        plane = np.asarray(d[i])
        value = float(plane[y, x])
        row = dict(index=i, value=value if np.isfinite(value) else None, stats=stats(plane), dq={}, saturation={})
        for k, a in masks.items():
            row['dq'][k] = dict(flags(a[i]), pixel=int(a[i, y, x]))
        for k in sources:
            sat = (plane >= threshold) if k == 'threshold' else (np.asarray(masks[k][i]) & 2) != 0
            row['saturation'][k] = dict(count=np.count_nonzero(sat), first=np.count_nonzero(sat & ~seen[k]))
            if sat[y, x]:
                result['first_saturation'].setdefault(k, i)
            seen[k] |= sat
        result['planes'].append(row)
    result['saturation_sources'] = sources
    return result


def inventory(meta, cache=None, context=None):
    refs = meta.get('ref_file', {})
    recorded = refs.get('crds', {}).get('context')
    selected = context or recorded
    root = Path(cache).resolve() if cache else None
    def check(name, kind):
        base = Path(str(name)).name
        item = {'recorded': str(name), 'local': None}
        if root and base not in ('', '.', '..', 'A', 'N/A', 'None'):
            for folder in (root/kind/'roman', root/kind):
                path = folder/base
                if path.is_file():
                    item.update(local=str(path), bytes=path.stat().st_size)
                    break
        return item
    files = {}
    for key, val in refs.items():
        if key != 'crds':
            files[key] = check(val.get('name') if hasattr(val, 'get') else val, 'references')
    return dict(context=str(recorded) if recorded else None, mapping=check(selected, 'mappings'),
                mismatch=bool(context and recorded and context != recorded), references=files,
                steps={k: str(v) for k, v in meta.get('cal_step', {}).items()})


def reference(tree):
    result = {}
    for k, a in tree.items():
        if hasattr(a, 'dtype') and a.dtype.kind in 'uifc' and a.ndim:
            result[k] = [stats(p) for p in a] if a.ndim > 2 else stats(a)
            if 'dq' in k.lower() or k == 'mask':
                result[k+'_flags'] = flags(a)
    if not result:
        raise ValueError('No top-level numeric reference arrays')
    return result


def calibrate(path, args):
    if not args.cache or not re.fullmatch(r'roman_\d+\.pmap', args.context or ''):
        raise ValueError('Supply --cache and a pinned --context roman_NNNN.pmap')
    if not inventory({}, args.cache, args.context)['mapping']['local']:
        raise ValueError('Local pmap missing')
    os.environ.update(CRDS_PATH=str(Path(args.cache).resolve()), CRDS_CONTEXT=args.context)
    import roman_datamodels as rdm
    from romancal.pipeline import ExposurePipeline
    dest = Path(args.out).resolve()
    with rdm.open(str(path)) as model:
        if type(model).__name__ != 'ScienceRawModel' or model.meta.exposure.type != 'WFI_IMAGE':
            raise ValueError('Need WFI imaging ScienceRawModel')
        dest.mkdir()
        os.chdir(dest)
        res = ExposurePipeline.call(model, output_dir=str(dest), save_results=False,
                                    steps={'source_catalog': {'skip': True}, 'tweakreg': {'skip': True}})
        image = res[0] if isinstance(res, (tuple, list)) else res
        if type(image).__name__ != 'ImageModel' or image.meta.cal_step.ramp_fit != 'COMPLETE':
            raise ValueError('No ramp-fitted image')
        image.save(str(dest/'local_cal.asdf'))
    with rdm.open(str(dest/'local_cal.asdf')) as check:
        audit = inventory(check.meta, os.environ['CRDS_PATH'], args.context)
        if audit['context'] != args.context or check.data.ndim != 2:
            raise ValueError('Output context or shape mismatch')
        report(dest/'audit.json', dict(input=str(path), fixture=args.fixture, shape=list(check.data.shape), audit=audit))


def plots(tree,info,dest):
    import numpy as np
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from astropy.visualization import simple_norm
    dest=Path(dest)
    if dest.exists() or dest.is_symlink():raise ValueError('Use a new PDF path')
    with PdfPages(dest) as pdf:
        pages=0
        if 'ramp' in info:
            rows=info['ramp']['planes'];x,y=info['ramp']['pixel']
            fig=Figure(figsize=(7,5),layout='constrained');a,b=fig.subplots(2,1,sharex=True)
            a.plot([r['value'] for r in rows],'ko-');a.set(title=f'Pixel ({x}, {y})',ylabel='Signal (native units)')
            for key in info['ramp']['saturation_sources']:
                b.step(range(len(rows)),[r['saturation'][key]['first'] for r in rows],label=key)
            if b.lines:b.legend()
            else:b.text(.5,.5,'No saturation information',ha='center',transform=b.transAxes)
            b.set(xlabel='Resultant index',ylabel='First crossings (pixels)');pdf.savefig(fig);pages+=1
        for name,data in tree.items():
            if not hasattr(data,'dtype') or data.dtype.kind not in 'iuf' or len(data.shape)<2:continue
            idx=(0,)*(len(data.shape)-2)
            plane=np.asarray(data[idx] if idx else data);ok=np.isfinite(plane)
            if not ok.any():continue
            fig=Figure(figsize=(8,3.6),layout='constrained');a,b=fig.subplots(1,2)
            img=a.imshow(plane,norm=simple_norm(plane[ok],stretch='asinh',percent=99.5),origin='lower',interpolation='nearest')
            fig.colorbar(img,ax=a,shrink=.75);b.hist(plane[ok],bins=80,histtype='step',log=True)
            b.set(xlabel='Stored value',ylabel='Pixels');fig.suptitle(f'{name}   /   leading indices {idx}   /   native array')
            pdf.savefig(fig);fig.clear();pages+=1
        if not pages:raise ValueError('No plottable arrays')
    info['pages']=pages


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['ramp', 'reference', 'audit', 'calibrate'])
    p.add_argument('input', help='Local Roman ASDF or engineering NPZ')
    p.add_argument('--fixture', action='store_true', help='Label synthetic ASDF input as engineering only')
    p.add_argument('--out', required=True, help='New JSON file or new calibration directory')
    p.add_argument('--pdf',help='Optional array maps, histograms and ramp PDF')
    p.add_argument('--pixel', nargs=2, type=int, default=[0, 0], metavar=('X', 'Y'))
    thresholds = p.add_mutually_exclusive_group()
    thresholds.add_argument('--threshold', type=float, help='Diagnostic threshold in ramp units')
    thresholds.add_argument('--sat-ref', help='Aligned local saturation ASDF or engineering NPZ, same units')
    p.add_argument('--cache', help='Local CRDS root')
    p.add_argument('--context', help='Pinned Roman pmap name')
    a = p.parse_args(argv)
    if a.pdf and (a.mode=='calibrate' or Path(a.pdf).resolve()==Path(a.out).resolve() or Path(a.out).exists()):p.error('Use new distinct outputs outside calibration mode')
    if a.mode != 'ramp' and (a.threshold is not None or a.sat_ref):
        p.error('Thresholds require ramp mode')
    offline()
    path = local(a.input)
    if a.mode == 'calibrate':
        return calibrate(path, a)
    import numpy as np
    fixture = path.suffix == '.npz'
    if fixture:
        f = np.load(path, allow_pickle=False)
    else:
        import asdf
        f = asdf.open(path)
    with f:
        t = f if fixture else f['roman']
        meta = t.get('meta', {})
        info = dict(input=str(path), mode=a.mode, fixture=fixture or a.fixture, model=str(meta.get('model_type')),
                    audit=inventory(meta, a.cache, a.context))
        if a.mode == 'ramp':
            threshold = a.threshold
            if a.sat_ref:
                ref = local(a.sat_ref)
                if (ref.suffix == '.npz') != fixture:
                    p.error('Do not mix NPZ and ASDF')
                with (np.load(ref, allow_pickle=False) if fixture else asdf.open(ref)) as rf:
                    rt = rf if fixture else rf['roman']
                    if not fixture:
                        rm = rt['meta']
                        if str(rm.get('reftype')).lower() != 'saturation' or rm['instrument']['detector'] != meta['instrument']['detector']:
                            p.error('Saturation reference type or detector mismatch')
                    threshold = np.array(rt['data'], copy=True)
                    if threshold.shape != t['data'].shape[1:]:
                        p.error('Saturation reference shape mismatch')
                    if 'dq' in rt and np.any(np.asarray(rt['dq']) != 0):
                        p.error('Reference DQ nonzero; use official saturation processing')
                info['saturation_reference'] = str(ref)
            info.update(ramp=ramp(t, a.pixel, threshold), threshold=a.threshold)
        if a.mode == 'reference':
            with path.open('rb') as fp:
                info.update(arrays=reference(t), sha256=hashlib.file_digest(fp, 'sha256').hexdigest())
        if a.pdf:plots(t,info,a.pdf)
        report(a.out, info)


if __name__ == '__main__':
    main()
