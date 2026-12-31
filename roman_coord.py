"""Coordinate selection for Roman WFI imaging. No target catalogue required."""
import hashlib, json, math, os, re, sys
from pathlib import Path
from datetime import datetime, timezone
from time import sleep as _retry_sleep
from collections import Counter
from functools import lru_cache

LIST_API = 'https://mast.stsci.edu/search/roman/api/v0.1/list_products'
PREFIX = 'mast:ROMAN/product/'
class Invalid(ValueError): pass

def coordinate_float(value):
    """Accept a leading Unicode minus sign in coordinate strings."""
    if isinstance(value, str) and value.startswith('\u2212'):
        value = '-' + value[1:]
    return float(value)

def check(ok, why):
    if not ok: raise Invalid(why)

CAOM = 'https://mast.stsci.edu/api/v0/invoke'
SEARCH = 'https://mast.stsci.edu/search/roman/api/v0.1/search'
sha = lambda b: hashlib.sha256(b).hexdigest()

def inside(pos, region):
    # Gnomonic projection centred on target: great-circle arcs are straight.
    k = region.upper().split()
    shape = k.pop(0)
    if k and k[0]=='ICRS': k.pop(0)
    a,b = map(math.radians,pos)
    c,s = math.cos(b),math.sin(b)
    if shape=='CIRCLE' and len(k)==3:
        u,v,r = map(math.radians,map(float,k))
        check(abs(v)<=math.pi/2 and 0<r<math.pi, 'circle')
        return s*math.sin(v)+c*math.cos(v)*math.cos(u-a)>=math.cos(r)
    check(shape=='POLYGON' and len(k)>=6 and not len(k)%2, 'unsupported region')
    pts=[]
    for x,y in zip(k[::2],k[1::2]):
        u,v=math.radians(float(x))-a,math.radians(float(y))
        check(abs(v)<=math.pi/2 and math.isfinite(u), 'vertex')
        pts.append((math.cos(v)*math.sin(u),c*math.sin(v)-s*math.cos(v)*math.cos(u),s*math.sin(v)+c*math.cos(v)*math.cos(u)))
    if max(t[2] for t in pts)<=0: return False
    check(min(t[2] for t in pts)>0, 'polygon crosses projection horizon')
    p=[(x/z,y/z) for x,y,z in pts]
    edges=list(zip(p,p[1:]+p[:1]))
    check(abs(sum(x*Y-X*y for (x,y),(X,Y) in edges))>1e-20,'degenerate polygon')
    hit=False
    for (x,y),(X,Y) in edges:
        if x*X+y*Y<=0 and abs(x*Y-y*X)<=1e-13*math.hypot(X-x,Y-y): return True
        if (y>0)!=(Y>0) and x-y*(X-x)/(Y-y)>0: hit=not hit
    return hit

def get(s, url, **kw):
    import requests
    try:
        return _get_once(s, url, **kw)
    except requests.Timeout:
        if url != CAOM:
            raise
        s.audit[-1]['retry_reason'] = 'CAOM timeout'
        return _get_once(s, url, **kw)


def _get_once(s, url, **kw):
    log=dict(utc=datetime.now(timezone.utc).isoformat(),url=url,query=kw)
    s.audit.append(log)
    with s.request('POST' if 'json' in kw else 'GET',url,allow_redirects=False,timeout=(8,45),**kw) as r:
        log.update(http=r.status_code,sha256=sha(r.content))
        check(r.status_code==200 and 'json' in r.headers.get('Content-Type','').lower(),f'HTTP {r.status_code} or non-JSON response')
        body=r.json()
        for k in ['results','data','products']:
            if isinstance(body, dict) and isinstance(body.get(k), list):log['rows']=len(body[k])
        return body

def online(s, src, pos, stats):
    ra,de=pos
    out=[]; seen=set(); total=None; page=1
    while True:
        if src=='CAOM':
            q=dict(service='Mast.Caom.Filtered.Position',params=dict(columns='obs_id,obsid,instrument_name,calib_level,filters,s_region,dataURL,dataRights',filters=[dict(paramName='obs_collection',values=['ROMAN'])],position=f'{ra},{de},0.016666666666666666'),format='json',pagesize=1000,page=page)
            j=get(s,CAOM,params={'request':json.dumps(q,separators=(',',':'))})
            check(j['status']=='COMPLETE' and not j.get('msg'),'CAOM query incomplete')
            p=j['paging']; rows=j['data']; n=p['rowsFiltered']; key='obsid'
            check(p['page']==page and p['rows']==len(rows) and n==p['rowsTotal'] and p['pagesFiltered'] in ([0,1] if n==0 else [math.ceil(n/p['pageSize'])]),'CAOM pagination mismatch')
        else:
            q=dict(target=[f'{ra} {de}'],radius=30,radius_units='arcminutes',offset=len(out),limit=1000,skip_count=False,sort_by=['fileSetName'],sort_desc=[False],select_cols='fileSetName s_region optical_element access ArchiveFileID dataset_category exposure_type productLevel detector program_category exposure_start_time visit_id calibration_software_version'.split())
            q['offset']=max(0,len(out)-1)
            j=get(s,SEARCH,json=q); p=j['search_params']; rows=j['results']; n=j['totalResults']; key='fileSetName'
            check(not j.get('messages') and p['offset']==q['offset'] and p['target']==q['target'] and len(rows)<=q['limit'] and p['sort_by'][0]==key,'WFI query or pagination error')
            if out:
                check(rows and rows[0]==out[-1],'WFI page boundary shifted')
                rows=rows[1:]
        check(type(n)==int and n>=0 and total in (None,n) and isinstance(rows,list),'result count unknown or changed')
        total=n
        for r in rows:
            check(r[key] and r[key] not in seen,'duplicate result across pages')

            seen.add(r[key]);out.append(r)
        stats.update(pages=page,rows=len(out),expected=n)
        if len(out)==n: return out
        check(rows and len(out)<n,'pagination truncated or out of bounds');page+=1

def reason(e):
    return str(e) if isinstance(e,Invalid) else type(e).__name__

def public_session():
    import requests
    import urllib.request
    from urllib.parse import urlsplit
    class PublicSession(requests.Session):
        """Keep netrc disabled; route HTTPS only via anonymous system proxies."""
        def __init__(self):
            super().__init__()
            self.trust_env = False
            self.verify = True
            self.headers['Accept-Encoding'] = 'identity'

        def request(self, method, url, **kwargs):
            host = urlsplit(url).hostname
            check(url.startswith('https://') and host, 'HTTPS required')
            cfg = urllib.request.getproxies()
            if sys.platform == 'darwin' and not any(cfg.get(k) for k in ('https','all','http')):
                cfg = urllib.request.getproxies_macosx_sysconf()
            if not urllib.request.proxy_bypass(host):
                for key in ('https', 'all', 'http'):
                    proxy = cfg.get(key, '')
                    if re.fullmatch(r'https?://(?:[a-zA-Z0-9._-]+|\[[0-9a-fA-F:]+\])(?::[0-9]{1,5})?/?', proxy):
                        kwargs['proxies'] = {'https': proxy}
                        break
            return super().request(method, url, **kwargs)
    return PublicSession()


@lru_cache(maxsize=4)
def search(pos):
    import requests
    m=dict(schema=1,utc=datetime.now(timezone.utc).isoformat(),position=pos,mode='live',sources={},parents={},gaps=[],files=[],endpoints=[CAOM,SEARCH,LIST_API])
    gaps=m['gaps']; parents=m['parents']; counts=Counter()
    with public_session() as s:
        s.trust_env=False
        s.audit=m['requests']=[]
        for src in ['CAOM','WFI']:
            stats=m['sources'][src]={};hits={}; bad=Counter()
            try:
                rows=online(s,src,pos,stats)
                for r in rows:
                    try:
                        pid,access,band=(r['obs_id'],r['dataRights'],r['filters']) if src=='CAOM' else (r['fileSetName'],r['access'],r['optical_element'])
                        if access!='PUBLIC':
                            bad['not public or access unknown']+=1;continue
                        if not inside(pos,r['s_region']):continue
                        check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]+',pid),'dataset')
                        hits[pid]=dict(band=band or 'UNKNOWN',region=r['s_region'],mode=r.get('exposure_type'),levels=r.get('productLevel',r.get('calib_level')),instrument=r.get('instrument_name','WFI'))
                        hits[pid].update({k:r[k] for k in ('obsid','dataURL','ArchiveFileID','dataset_category','detector','program_category','visit_id','exposure_start_time','calibration_software_version') if k in r})
                        hits[pid]['access']=access
                    except Exception as e:bad[reason(e)]+=1
                stats.update(hits=len(hits),excluded=dict(bad),ok=True)
                if bad:gaps.append(f'{src} excluded/unresolved geometry {dict(bad)}')
                for pid,r in hits.items():
                    item=parents.setdefault(pid,dict(band=r['band'],indices={}))
                    if item['band']!=r['band']:gaps.append(pid+' filter mismatch')
                    item['indices'][src]=r
            except Exception as e:
                stats.update(ok=False,error=reason(e));gaps.append(src+' failed '+reason(e))
            print(src,stats,flush=True)
        for p in parents.values():counts['+'.join(p['indices'])]+=1
        m['overlap']=dict(counts)
        products(s,m)
    return m

def products(s, m, *, runner=None):
    ids = sorted(m['parents'])
    batches = [ids[i:i+20] for i in range(0, len(ids), 20)]
    if runner is not None:
        results = runner(m, batches)
    else:
        results = (fetch_products(s, batch) for batch in batches)
    merge_products(m, results)


def _product_timeout(exc):
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, Invalid):
        return False
    import requests
    from urllib3.exceptions import ReadTimeoutError, ConnectTimeoutError, NewConnectionError
    # requests may wrap a body read timeout in ConnectionError. Do not
    # classify arbitrary network errors, TLS, DNS or proxy failures by text.
    if isinstance(exc, (requests.Timeout, ReadTimeoutError)):
        return True
    if isinstance(exc, ConnectTimeoutError):
        return not isinstance(exc, NewConnectionError)
    if type(exc) is requests.ConnectionError and exc.args:
        return isinstance(exc.args[0], (ReadTimeoutError, TimeoutError))
    return False


def _product_page(s, batch):
    params = {'dataset_ids': ','.join(batch)}
    for attempt, delay in enumerate((1, 2, None), 1):
        audit = getattr(s, 'audit', None)
        start = len(audit) if isinstance(audit, list) else None
        try:
            return get(s, LIST_API, params=params)
        except Exception as exc:
            if not _product_timeout(exc):
                raise
            if start is not None:
                if len(audit) == start:
                    audit.append(dict(url=LIST_API, query=dict(params=params)))
                audit[-1].update(attempt=attempt, error=type(exc).__name__, retry_delay_s=delay)
                if delay is not None:
                    audit[-1]['retry_reason'] = 'product timeout'
            if delay is None:
                raise
            _retry_sleep(delay)


def fetch_products(s, batch):
    try:
        j = _product_page(s, batch)
        rows = j['products']
        check(isinstance(rows, list), 'invalid product list')
        # Only explicit truncation warrants splitting. Never fan out HTTP,
        # transport, server-message or malformed-response failures.
        if not j.get('messages') and (j.get('next') or
                (type(j.get('totalResults')) is int and j['totalResults'] > len(rows))):
            if len(batch) > 1:
                mid = len(batch)//2
                left, a = fetch_products(s, batch[:mid])
                right, b = fetch_products(s, batch[mid:])
                return left + right, a + b
        check(not j.get('messages') and not j.get('next') and
              j.get('totalResults', len(rows)) == len(rows), 'product list pagination unresolved')
        check(all(r['dataset'] in batch for r in rows), 'unexpected product parent dataset')
        return rows, []
    except Exception as e:
        return [], [key + ' list_products failed ' + reason(e) for key in batch]


def merge_products(m, results):
    parents=m['parents']; gaps=m['gaps']; data={}; blocked=set(); ids=sorted(parents)
    def add(rows,requested):
        check(isinstance(rows,list) and all(r['dataset'] in requested for r in rows),'unexpected product parent dataset')
        for r in rows:
            pid=r['dataset']
            try:
                check(r['access']=='PUBLIC','not PUBLIC')
                name=r['filename']; uri=r['jdaviz_uri']; size=r['size']; level=str(r['category'])
                kind=(r.get('file_suffix') or r.get('type') or level).lstrip('_').lower()
                check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+-]{0,219}',name) and uri==PREFIX+name,'invalid product URI')
                check(re.fullmatch('[A-Za-z0-9_-]+',level) and kind,'missing category')
                band=r.get('filters')
                if band and band.lower() not in ('none','n/a') and band.upper()!=parents[pid]['band'].upper():
                    gaps.append(name+' product filter differs from parent record')
                if type(size)!=int or size<=0:
                    gaps.append(name+' byte count unknown');size=None
                f=dict(name=name,uri=uri,size=size,kind=kind,level=level,access='PUBLIC')
                if uri in data:
                    check(all(data[uri][k]==v for k,v in f.items()),'conflicting metadata for same URI')
                item=data.setdefault(uri,dict(**f,parents=[],versions={}))
                if pid in item['parents']:gaps.append(pid+' duplicate link to '+name)
                item['parents'].append(pid)
                item['versions'][pid]=r.get('calibration_software_version')
            except Exception as e:
                gaps.append(f"{pid} {r.get('filename')} {reason(e)}")
                if r.get('jdaviz_uri'):blocked.add(r['jdaviz_uri'])
    for rows, failures in results:
        gaps.extend(failures)
        add(rows, parents)
    found=set()
    for uri,f in sorted(data.items()):
        if uri in blocked:continue
        f['parents']=sorted(set(f['parents']));found.update(f['parents']);m['files'].append(f)
    for pid in sorted(set(ids)-found):gaps.append(pid+' no public files resolved')
    by_parent = {key: [] for key in parents}
    for product in m['files']:
        for key in product['parents']:
            by_parent[key].append(product)
    for pid,p in parents.items():
        links=by_parent[pid]
        ca=p['indices'].get('CAOM');wf=p['indices'].get('WFI')
        if ca and ca.get('dataURL') not in {f['uri'] for f in links}:gaps.append(pid+' CAOM primary product URI not matched')
        if wf and wf.get('levels'):
            missing=set(str(wf['levels']).replace(' ','').split(','))-{f['level'] for f in links}
            if missing:gaps.append(pid+' WFI unresolved levels '+','.join(sorted(missing)))

FILTERS = {'F062','F087','F106','F129','F146','F158','F184','F213'}

def validate(ra, dec):
    ra, dec = float(ra), float(dec)
    check(0 <= ra < 360 and -90 <= dec <= 90, 'Invalid ICRS: RA [0,360), Dec [-90,90]')
    return ra, dec


def label(ra, dec):
    ra, dec = validate(ra, dec)
    return f'ICRS {ra:.7f} {dec:+.7f} deg'


def output(ra, dec, stage):
    ra, dec = validate(ra, dec)
    return Path(f'WFI_{ra!r}_{dec:+}_{stage}')


def band(name, level):
    pattern = (r'r\d{19}_\d{4}_wfi(?:0[1-9]|1[0-8])_(f\d{3})_cal\.asdf' if level == 2
               else r'r[\w.+-]+_(f\d{3})_coadd\.asdf')
    m = re.fullmatch(pattern, Path(name).name, re.I)
    return m[1].upper() if m else None


def covers(path, ra, dec):
    import roman_datamodels as rdm
    with rdm.open(str(path)) as model:
        ny, nx = model.data.shape
        w = model.meta.wcs
        x, y = map(float, w.invert(ra, dec))
        if not (-.5 <= x < nx-.5 and -.5 <= y < ny-.5): return False
        from astropy.coordinates import SkyCoord
        u, v = w(x, y)
        return SkyCoord(ra, dec, unit='deg').separation(SkyCoord(float(u), float(v), unit='deg')).arcsec < .1


def resolve(ra, dec, local=None, filters=None, level=2):
    ra, dec = validate(ra, dec)
    check(level in (2, 3), 'Expected level 2 or 3')
    if isinstance(filters, str): filters = [filters]
    wanted = {str(f).upper() for f in filters} if filters else FILTERS
    check(wanted <= FILTERS, 'Unknown WFI filter: '+str(wanted-FILTERS))
    if local is None:
        if os.getenv('ROMAN_ARCHIVE_ONLY') != '1':
            base = Path(__file__).resolve().parent.parent
            data = os.getenv('ROMAN_DATA')
            patterns = ('*/L2','*/data/L2','*/rgb_data') if level==2 else ('*/L3','*/data/L3')
            roots = [Path(data).expanduser()] if data else sorted({p for pat in patterns for p in base.glob(pat) if p.is_dir()})
            selected = resolve(ra,dec,roots,wanted,level) if roots else []
            if selected or data:
                print(f'Local only: {len(selected)} L{level}; not an archive census',file=sys.stderr)
                return selected
        m = search((ra, dec))
        if m['gaps']:
            print('WARNING: incomplete archive metadata:', len(m['gaps']), *m['gaps'][:3], file=sys.stderr)
        names = sorted({f['name'] for f in m['files'] if band(f['name'],level) in wanted})
        if not names and m['gaps']: raise Invalid('Incomplete archive response; coverage unresolved')
        return names
    if isinstance(local, (str,Path)): local=[local]
    files = {}
    for root in local:
        root = Path(root).expanduser().resolve()
        check(root.exists(), 'Missing path: '+str(root))
        for path in (root.rglob('*_cal.asdf' if level==2 else '*_coadd.asdf') if root.is_dir() else [root]):
            if band(path,level) not in wanted: continue
            check(path.name not in files or path.resolve()==files[path.name], 'Conflicting copies: '+path.name)
            files[path.name] = path.resolve()
    return [str(p) for _,p in sorted(files.items()) if covers(p,ra,dec)]