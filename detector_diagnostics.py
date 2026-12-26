"""Local WFI diagnostics. Pixel coordinates are zero-based (x,y)."""
from pathlib import Path
from functools import lru_cache
import numpy as np


@lru_cache(None)
def bit_names(key):
    if key.endswith('2'):
        return {}  # no secondary-bit vocabulary in roman_datamodels 1.2
    try:
        from roman_datamodels.dqflags import group, pixel
    except ImportError:
        return {}
    return {int(b): b.name for b in (group if key in ('resultantdq','groupdq') else pixel)}


def decode(value, key='dq'):
    v = int(value)
    if v < 0:
        raise ValueError('Negative DQ')
    return [bit_names(key).get(1 << i, f'UNKNOWN_{1<<i}') for i in range(v.bit_length()) if v & (1 << i)]


def number(x):
    return float(x) if np.isfinite(x) else None


def timing(tree):
    e = tree.get('meta', {}).get('exposure', tree)
    n = tree['data'].shape[0]
    pattern = e.get('read_pattern', [])
    dt = number(float(e.get('frame_time') or 0))
    result = dict(planes=n, nresultants=e.get('nresultants'), frame_time_s=dt,
                  data_problem=e.get('data_problem'), groups=[], status='HOLD')
    try:
        pat = [[int(i) for i in row if isinstance(i, (int, np.integer))] for row in pattern]
        reads = [i for row in pat for i in row]
        result.update(pattern_count=len(pat), read_pattern=pat, reads_per_group=list(map(len,pat)),
                      count_mismatch=result['nresultants'] is not None and int(result['nresultants']) != n)
        if (len(pat)!=n or not all(pat) or any(len(a)!=len(b) for a,b in zip(pattern,pat))
                or reads[0]<1 or reads!=sorted(set(reads))):
            return result
    except (TypeError, ValueError, IndexError):
        return result
    result['status'] = 'PATTERN_ONLY'
    if dt and dt>0:
        result.update(status='TIMED', groups=[dict(index=i, mean_s=np.mean(g)*dt,
                      read_span_s=[g[0]*dt,g[-1]*dt]) for i,g in enumerate(pat)])
    return result


def samples(tree, pixels, clock, threshold=None):
    d = tree['data']
    n,h,w = d.shape
    rows = []
    for x,y in pixels:
        if not (0<=x<w and 0<=y<h):
            raise ValueError('Pixel outside ramp')
        v = np.asarray(d[:,y,x], dtype=float)
        row = dict(pixel=[x,y], values=list(map(number,v)), delta=list(map(number,np.diff(v))), dq={}, first={})
        if 'reference_read' in tree:
            row['reference_read'] = number(tree['reference_read'][y,x])
        masks = {}
        if threshold is not None:
            t = np.broadcast_to(threshold,(h,w))[y,x]
            row['threshold'] = number(t)
            masks['threshold'] = v>=t
        for k in ('groupdq','resultantdq','pixeldq','pixeldq2','dq','dq2'):
            if k not in tree:
                continue
            q = np.atleast_1d(tree[k][...,y,x])
            row['dq'][k] = [dict(value=int(i), names=decode(i,k)) for i in q]
            if k in ('groupdq','resultantdq'):
                masks[k] = (q & 2)!=0
        for k,m in masks.items():
            i = int(m.argmax()) if m.any() else -1
            row['first'][k] = dict(index=i, read_span_s=clock['groups'][i]['read_span_s'] if i>=0 and clock['groups'] else None)
        rows.append(row)
    return rows


def details(tree,pixels,threshold=None):
    inst = tree.get('meta',{}).get('instrument',{})
    clock = timing(tree)
    return dict(timing=clock, samples=samples(tree,pixels,clock,threshold),
                encoding={k:inst.get(k) for k in ('l1_reference_read_added','l1_data_encoding_offset_removed','data_encoding_offset')},
                ancillary={k:list(tree[k].shape) for k in ('reference_read','reference_amp33','amp33','resultantdq') if k in tree})


def identity(meta):
    i,e = meta['instrument'],meta['exposure']
    result = dict(detector=str(i['detector']),filter=str(i['optical_element']),start=str(e['start_time']),type=str(e['type']))
    if result['type']!='WFI_IMAGE' or any(v in ('','?','None') for v in result.values()):
        raise ValueError('Incomplete WFI imaging identity')
    return result


def match(a,b):
    key = identity(a)
    if key!=identity(b) or a['exposure']['start_time']!=b['exposure']['start_time']:
        raise ValueError('Exposure mismatch')
    return key


def convert(shape1,shape2,xy,reverse=False):
    if tuple(shape1)!=(4096,4096) or tuple(shape2)!=(4088,4088):
        raise ValueError('Only full-frame 4096 -> 4088 mapping is supported')
    result = [i+(4 if reverse else -4) for i in xy]
    if any(i<0 or i>=4088 for i in (xy if reverse else result)):
        raise ValueError('Outside trimmed science area')
    return result


def paired(tree,args,inventory):
    import asdf
    src = Path(args.l2).resolve(strict=True)
    if src.is_dir():
        expected = Path(args.input).name.removesuffix('_uncal.asdf')+'_cal.asdf'
        found = list(src.rglob(expected))
        if len(found)!=1:
            raise ValueError('Need one matching *_cal.asdf')
        src = found[0]
    with asdf.open(src) as af:
        c = af['roman']
        key = match(tree['meta'],c['meta'])
        s1,s2 = tree['data'].shape[1:],c['data'].shape
        xy = args.pixel or []
        if args.sky:
            x,y = c['meta']['wcs'].invert(*args.sky)
            xy = xy+[convert(s1,s2,[int(np.floor(float(t)+.5)) for t in (x,y)],True)]
        if args.l2_pixel:
            xy = xy+[convert(s1,s2,p,True) for p in args.l2_pixel]
        pairs = []
        for p in xy:
            x,y = convert(s1,s2,p)
            pairs.append(dict(l1=p,l2=[x,y],dq=int(c['dq'][y,x]),names=decode(c['dq'][y,x])))
        args.pixel = xy
        return dict(path=str(src),identity=key,pixels=pairs,audit=inventory(c['meta'],args.cache,args.context))


def difference(a,b):
    if a.shape!=b.shape:
        raise ValueError('Array shape mismatch')
    result = dict(dtypes=[str(a.dtype),str(b.dtype)],different=0,both_finite=0,finite_mismatch=0,
                  both_nan=0,max_abs=None,nonfinite=[0,0])
    for i in range(0,len(a),256):
        u,v = np.asarray(a[i:i+256]),np.asarray(b[i:i+256])
        f,g = np.isfinite(u),np.isfinite(v)
        nan = np.isnan(u)&np.isnan(v)
        result['different'] += int(((u!=v)&~nan).sum())
        result['both_nan'] += int(nan.sum())
        result['finite_mismatch'] += int((f!=g).sum())
        result['nonfinite'][0] += int((~f).sum())
        result['nonfinite'][1] += int((~g).sum())
        ok = f&g
        result['both_finite'] += int(ok.sum())
        if ok.any():
            result['max_abs'] = max(result['max_abs'] or 0,float(abs(u[ok].astype(float)-v[ok].astype(float)).max()))
    return result


def wcs_check(a,b,shape,sky=None):
    from astropy.coordinates import SkyCoord
    if a is None or b is None:
        return dict(status='MISSING',present=[a is not None,b is not None])
    def axis(n):
        edge = 20 if n>41 else 0
        return np.linspace(edge,n-1-edge,9)
    y,x = map(axis,shape)
    grid = [v.ravel() for v in np.meshgrid(x,y)]
    ca,cb = [SkyCoord(*w(*grid),unit='deg') for w in (a,b)]
    sep = ca.separation(cb).mas
    good = sep[np.isfinite(sep)]
    out = dict(status='OK' if good.size==sep.size else 'HOLD',finite=good.size,total=sep.size,
               median_mas=float(np.median(good)) if good.size else None,max_mas=float(good.max()) if good.size else None)
    if sky:
        p,q = [np.asarray(w.invert(*sky),float) for w in (a,b)]
        out.update(sky_deg=sky,archive_xy=list(map(number,p)),rerun_xy=list(map(number,q)),delta_xy=list(map(number,q-p)))
        if not np.isfinite([p,q]).all():
            out['status']='HOLD'
    return out


def compare(left,right,pixels,sky,inventory,cache):
    import asdf
    with asdf.open(left) as fa, asdf.open(right) as fb:
        a,b = fa['roman'],fb['roman']
        ma,mb = a['meta'],b['meta']
        key = match(ma,mb)
        shape = a['data'].shape
        if len(shape)!=2 or b['data'].shape!=shape:
            raise ValueError('Image shape mismatch')
        arrays = {}
        for k in ('data','err','dq','dq2','var_poisson','var_rnoise','var_flat'):
            if k not in a or k not in b:
                arrays[k] = dict(status='MISSING',present=[k in a,k in b])
                continue
            if a[k].shape!=shape:
                raise ValueError('Inconsistent '+k)
            r = arrays[k] = difference(a[k],b[k])
            r['pixels'] = []
            for x,y in pixels:
                if not (0<=x<shape[1] and 0<=y<shape[0]):
                    raise ValueError('Pixel outside image')
                vals = [t[k][y,x] for t in (a,b)]
                row = dict(pixel=[x,y],values=list(map(number,vals)))
                if k.startswith('dq'):
                    row['decoded'] = [decode(v,k) for v in vals]
                r['pixels'].append(row)
        units = [{k:str(v) for k,v in m.items() if 'unit' in k.lower()} for m in (ma,mb)]
        for t,u in zip((a,b),units):
            for k in arrays:
                if getattr(t.get(k),'unit',None) is not None:
                    u[k]=str(t[k].unit)
        audits = [inventory(m,cache) for m in (ma,mb)]
        phot = [{k:str(v) for k,v in m.get('photometry',{}).items()} for m in (ma,mb)]
        return dict(archive=str(left),rerun=str(right),identity=key,shape=shape,arrays=arrays,units=units,
                    photometry=phot, photometry_match=phot[0]==phot[1] if all(phot) else None,
                    units_match=units[0]==units[1] if all(units) else None,audits=audits,
                    metadata_equal={k:audits[0][k]==audits[1][k] for k in ('context','steps','references')},
                    wcs=wcs_check(ma.get('wcs'),mb.get('wcs'),shape,sky))
