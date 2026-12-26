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
    for key in ('numpy', 'asdf', 'roman_datamodels', 'astropy', 'photutils', 'crds', 'romancal', 'stcal', 'stpipe', 'stpsf'):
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


def flags(a,key='dq'):
    from detector_diagnostics import decode
    import numpy as np
    a = np.asarray(a)
    if a.dtype.kind != 'u':
        raise ValueError('DQ must be unsigned integer')
    union = int(np.bitwise_or.reduce(a.ravel(), initial=0))
    counts = {str(1 << i): np.count_nonzero(a & (1 << i)) for i in range(union.bit_length()) if union & (1 << i)}
    return dict(nonzero=np.count_nonzero(a),bit_counts=counts,bit_names={k:decode(int(k),key)[0] for k in counts})


def ramp(tree, xy, threshold=None):
    import numpy as np
    d = tree['data']
    n, h, w = d.shape
    x, y = xy
    if not (0 <= x < w and 0 <= y < h and n):
        raise ValueError('Invalid ramp or pixel')
    result = dict(shape=list(d.shape), pixel=xy, planes=[], dq={}, first_saturation={})
    masks = {}
    for k in ('groupdq', 'resultantdq', 'pixeldq', 'pixeldq2', 'dq', 'dq2'):
        if tree.get(k) is None:
            continue
        a = tree[k]
        if a.shape == (h, w):
            result['dq'][k] = dict(flags(a,k), pixel=int(a[y, x]))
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
            row['dq'][k] = dict(flags(a[i],k), pixel=int(a[i, y, x]))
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
                if path.is_file() and path.stat().st_size:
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
                result[k+'_flags'] = flags(a,k)
    if not result:
        raise ValueError('No top-level numeric reference arrays')
    return result


def calibrate(path, args):
    if not args.cache or not re.fullmatch(r'roman_\d+\.pmap', args.context or ''):
        raise ValueError('Supply --cache and a pinned --context roman_NNNN.pmap')
    if not inventory({}, args.cache, args.context)['mapping']['local']:
        raise ValueError('Local pmap missing')
    os.environ.update(CRDS_PATH=str(Path(args.cache).resolve()), CRDS_CONTEXT=args.context)
    from detector_official import pipeline
    return pipeline(path,args,inventory,report,local)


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
            groups=info['ramp']['timing']['groups']
            axis=[g['mean_s'] for g in groups] if groups else range(len(rows))
            for s in info['ramp']['samples']:
                a.plot(axis,s['values'],'o-',label=str(s['pixel']))
                if s.get('threshold') is not None:a.axhline(s['threshold'],ls=':',color=a.lines[-1].get_color())
            a.legend();a.set(title='Stored ramp',ylabel='Signal (native units)')
            for key in info['ramp']['saturation_sources']:
                b.step(axis,[r['saturation'][key]['first'] for r in rows],label=key)
            if b.lines:b.legend()
            else:b.text(.5,.5,'No saturation information',ha='center',transform=b.transAxes)
            b.set(xlabel='Mean read time (s)' if groups else 'Resultant index',ylabel='First crossings (pixels)');pdf.savefig(fig);pages+=1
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
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False,formatter_class=argparse.RawDescriptionHelpFormatter,epilog='''Examples (python roman.py detector ...):
  ramp raw.asdf --pixel 10 12 --pixel 12 12 --out ramp.json
  saturation raw.asdf --mask-ref mask.asdf --sat-ref sat.asdf --grow 2 --out runs
  calibrate raw.asdf --cache cache --context roman_0104.pmap --full --abs-refcat stars.ecsv --out run
  compare archive.asdf run/local_cal.asdf --sky 10 20 --out diff.json''')
    p.add_argument('mode', choices=['ramp', 'reference', 'audit', 'calibrate','saturation','compare','dq'])
    p.add_argument('input', help='Local Roman ASDF or engineering NPZ')
    p.add_argument('rerun',nargs='?',help='Second local L2 ASDF for compare')
    p.add_argument('--fixture', action='store_true', help='Label synthetic ASDF input as engineering only')
    p.add_argument('--out', required=True, help='New directory for saturation/calibrate, new JSON otherwise')
    p.add_argument('--pdf',help='Optional array maps, histograms and ramp PDF')
    p.add_argument('--pixel', nargs=2, type=int, action='append', metavar=('X', 'Y'),help='Repeatable zero-based input pixel')
    p.add_argument('--l2',help='Matched local L2 file or directory to search by exposure basename')
    p.add_argument('--l2-pixel',nargs=2,type=int,action='append',help='Full-frame L2 x y to map to L1')
    p.add_argument('--sky',nargs=2,type=float,metavar=('RA','DEC'),help='ICRS degrees via L2 WCS')
    p.add_argument('--mask-ref',help='Local MaskRefModel for saturation')
    p.add_argument('--grow','--n-pix-grow-sat',type=int,action='append',help='Official growth radius; saturation always includes zero and default')
    p.add_argument('--backup',type=int,help='Official backward flagging count')
    p.add_argument('--full',action='store_true',help='Enable source_catalog and tweakreg; local absolute catalog required')
    p.add_argument('--gaia-backend',choices=['tap','s3'],help='Offline snapshot type; s3 requires --gaia-release dr3')
    p.add_argument('--gaia-release', choices=['dr3','dr4','latest'],help='Offline Gaia snapshot for --full; requires --l2 and --gaia-cache')
    p.add_argument('--gaia-cache', type=Path)
    p.add_argument('--gaia-pin', help='Exact cached Gaia SHA256')
    p.add_argument('--gaia-clean',action='store_true')
    p.add_argument('--gaia-max-ruwe',type=float)
    p.add_argument('--gaia-holdout',type=float)
    p.add_argument('--abs-refcat',help='Local absolute reference catalog; no online fallback')
    p.add_argument('--save-steps',nargs='+',choices='dq_init saturation refpix dark_decay wfi18_transient linearity rampfit dark_current assign_wcs photom flatfield'.split(),help='Save named intermediate products')
    thresholds = p.add_mutually_exclusive_group()
    thresholds.add_argument('--threshold', type=float, help='Diagnostic threshold in ramp units')
    thresholds.add_argument('--sat-ref', help='Aligned local saturation ASDF or engineering NPZ, same units')
    p.add_argument('--cache', help='Local CRDS root')
    p.add_argument('--context', help='Pinned Roman pmap name')
    a = p.parse_args(argv)
    if any([a.gaia_backend,a.gaia_release,a.gaia_cache,a.gaia_pin is not None,a.gaia_clean,
            a.gaia_max_ruwe is not None,a.gaia_holdout is not None]):
        if a.gaia_backend=='s3':
            from gaia_s3 import require_options
            require_options(a.gaia_release,a.gaia_clean,a.gaia_max_ruwe,True)
        if not (a.full and a.mode=='calibrate' and a.gaia_cache and a.gaia_release and a.l2 and not a.abs_refcat):
            p.error('Gaia requires calibrate --full --l2 FILE --gaia-release VERSION --gaia-cache DIR; omit --abs-refcat')
    if Path(a.out).exists() or Path(a.out).is_symlink():p.error('Use a new output')
    if a.pdf and (a.mode in ('calibrate','compare') or Path(a.pdf).exists() or Path(a.pdf).is_symlink() or Path(a.pdf).resolve()==Path(a.out).resolve()):p.error('Use a distinct new PDF in inspection or saturation mode')
    if (a.mode=='compare')!=bool(a.rerun):p.error('Only compare requires a second input')
    if (a.threshold is not None and a.mode!='ramp') or (a.sat_ref and a.mode not in ('ramp','saturation')):p.error('Invalid threshold mode')
    if a.mask_ref and a.mode!='saturation':p.error('--mask-ref requires saturation')
    if (a.full or a.abs_refcat) and a.mode!='calibrate' or a.abs_refcat and not a.full:p.error('Use calibrate --full --abs-refcat FILE')
    if a.l2 and a.mode not in ('ramp','saturation','calibrate'):p.error('Invalid --l2 mode')
    if (a.l2_pixel or a.sky and a.mode!='compare') and not a.l2:p.error('Supply --l2')
    if a.sky and not (0<=a.sky[0]<360 and -90<=a.sky[1]<=90):p.error('Invalid ICRS degrees')
    if (a.save_steps or a.grow or a.backup is not None) and a.mode not in ('saturation','calibrate'):p.error('Official modes only')
    if min((a.grow or [0])+[a.backup or 0])<0 or a.mode=='calibrate' and len(a.grow or [])>1:p.error('Use nonnegative parameters and one calibration grow value')
    if a.mode=='saturation' and set(a.save_steps or [])-{'dq_init','saturation'}:p.error('Only dq_init and saturation available')
    offline()
    path = local(a.input)
    from detector_diagnostics import details,paired,compare,decode
    if a.mode=='saturation':
        from detector_official import saturation
        return saturation(path,a,inventory,report,local)
    if a.mode=='compare':
        return report(a.out,dict(mode=a.mode,fixture=a.fixture,**compare(path,local(a.rerun),a.pixel or [],a.sky,inventory,a.cache)))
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
            if a.l2:info['pair']=paired(t,a,inventory)
            pixels=a.pixel or [[0,0]]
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
            info.update(ramp=ramp(t, pixels[0], threshold), threshold=a.threshold)
            info['ramp'].update(details(t,pixels,threshold))
        if a.mode=='dq':
            info['dq']={}
            for k in ('dq','dq2','pixeldq','pixeldq2','groupdq','resultantdq','mask'):
                if k not in t:continue
                arr=t[k]; entry=info['dq'][k]=dict(flags(arr,k),pixels=[])
                for x,y in a.pixel or []:
                    if not (0<=x<arr.shape[-1] and 0<=y<arr.shape[-2]):raise ValueError('Pixel outside DQ')
                    entry['pixels'].append(dict(pixel=[x,y],values=[dict(value=int(v),names=decode(v,k)) for v in np.atleast_1d(arr[...,y,x])]))
            if not info['dq']:raise ValueError('No DQ arrays')
        if a.mode == 'reference':
            with path.open('rb') as fp:
                info.update(arrays=reference(t), sha256=hashlib.file_digest(fp, 'sha256').hexdigest())
        if a.pdf:plots(t,info,a.pdf)
        report(a.out, info)


if __name__ == '__main__':
    main()