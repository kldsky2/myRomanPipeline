"""Public Roman archive: query metadata or replay a frozen inventory offline."""
import argparse
from collections import deque
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.parse import urlsplit, unquote

if __package__:
    from . import roman_coord as coord
else:
    import roman_coord as coord

API = 'https://mast.stsci.edu/search/roman/api/v0.1/get_product_dl_info'
CHUNK = 1024 * 1024
BACKOFF = (1, 2, 4)


class Invalid(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Invalid(message)


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def freeze(result):
    # Never attach download information, response URLs or session state.
    payload = json.loads(json.dumps(result, allow_nan=False))
    for i, f in enumerate(payload['files'], 1):
        f['id'] = i
    for p in payload['parents'].values():
        for row in p.get('indices', {}).values():
            if not str(row.get('dataURL')).startswith(coord.PREFIX):
                row.pop('dataURL', None)
    require(not re.search(r'(?i)(signature=|x-amz-|[?&]token=)', json.dumps(payload)),
            'Unexpected signed metadata')
    return dict(payload=payload, sha256=digest(payload))


def load(doc):
    m = doc['payload']
    require(doc['sha256'] == digest(m) and m['schema'] == 1, 'Manifest checksum or schema mismatch')
    seen = set()
    for pid, parent in m['parents'].items():
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', pid) and
                re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_+\-]{0,99}', parent['band']), 'Unsafe parent or filter')
    for i, f in enumerate(m['files'], 1):
        name, size = f['name'], f['size']
        require(type(f['id']) is int and f['id'] == i and f['access'] == 'PUBLIC' and
                re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+\-]{0,219}', name) and
                not name.lower().endswith(('.part', '.state.json', '.lock')) and
                name.lower() not in seen and f['uri'] == coord.PREFIX + name and
                not any(k.lower().endswith('url') for k in f) and
                re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', f['level']) and
                re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+ -]*', f['kind']) and
                isinstance(f['parents'], list) and f['parents'] and set(f['parents']) <= m['parents'].keys() and
                (size is None or type(size) is int and size > 0) and
                ('sha256' not in f or re.fullmatch('[0-9a-f]{64}', f['sha256'])),
                'Invalid product, URI, access, ID, size or duplicate name')
        seen.add(name.lower())
    return m


def bands(m, f):
    return sorted({m['parents'][pid]['band'].upper() for pid in f['parents']})


def relative(m, f):
    filters = bands(m, f)
    return Path('L' + f['level'], filters[0] if len(filters) == 1 else 'MULTI', f['name'])


def check_destination(path):
    table = path.with_suffix('.csv')
    summary = table.with_name(table.stem + '_summary.csv')
    require(path.suffix.lower() == '.json' and not any(os.path.lexists(p) for p in (path, table, summary)),
            'Use a new JSON name with unused CSV companions')
    return table, summary


def save(doc, path):
    m = load(doc)
    table, summary = check_destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = {}
    with path.open('x', encoding='utf8') as stream:
        json.dump(doc, stream, indent=2, ensure_ascii=False)
    with table.open('x', newline='', encoding='utf8') as stream:
        w = csv.writer(stream)
        pid_columns = ['pids'] if m.get('query_pids') else []
        w.writerow('id level kind filters size_bytes name uri parents access relative_path'.split() + pid_columns)
        for f in m['files']:
            key = f['level'], f['kind'], '|'.join(bands(m, f))
            w.writerow([f['id'], *key, f['size'], f['name'], f['uri'], '|'.join(f['parents']),
                        f['access'], relative(m, f).as_posix()] +
                       (['|'.join(sorted({m['parents'][k]['pid'] for k in f['parents']}))] if pid_columns else []))
            counts = groups.setdefault(key, [0, 0, 0])
            counts[0] += 1
            counts[1] += f['size'] or 0
            counts[2] += f['size'] is None
    with summary.open('x', newline='', encoding='utf8') as stream:
        w = csv.writer(stream)
        w.writerow('level kind filters files known_bytes unknown_sizes'.split())
        for key in sorted(groups):
            w.writerow([*key, *groups[key]])


def mjd(value):
    from astropy.time import Time
    import math
    try:
        t = float(value)
    except (ValueError, TypeError):
        text = str(value).strip()
        if text.endswith('+00:00'):
            text = text[:-6]
        t = Time(text, scale='utc').mjd
    require(math.isfinite(t), 'Invalid MJD')
    return t


def observation(key, parent):
    indices = parent.get('indices', {})
    rows = [parent, indices.get('WFI', {}), indices.get('CAOM', {})]

    def get(*names):
        return next((str(row[n]).strip() for row in rows for n in names
                     if row.get(n) not in (None, '')), '')

    visit = get('visit_id', 'visit')
    pid = get('pid', 'program_id', 'program', 'proposal_id')
    roman = re.match(r'^[rR](\d{5})\d{14}(?:_|$)', key)
    if not pid and roman:
        pid = roman[1]
    start = get('exposure_start_time', 't_min', 'mjd', 'start_time')
    try:
        time = mjd(start) if start else None
    except (ValueError, ImportError):
        # Legacy product-only replay can run without Astropy.
        time = None
    return dict(parent=key, pid=pid, visit=visit, detector=get('detector'),
                band=parent['band'], start=start, mjd=time, region=get('region', 's_region'))


def positions(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        data = []
        for i, raw in enumerate(csv.DictReader(stream), 1):
            row = {k.lower(): v for k, v in raw.items()}
            label = row.get('id') or row.get('source_id') or row.get('name') or str(i)
            data.append((label, *coord.validate(row['ra'], row['dec'])))
    require(data and len({r[0] for r in data}) == len(data), 'Expected unique, nonempty coordinate list')
    return data


def crossmatch(targets, catalog, radius):
    from astropy.coordinates import SkyCoord, search_around_sky
    import astropy.units as u
    require(0 < radius <= 648000, 'Invalid radius in arcsec')
    def sky(rows):
        return SkyCoord([r[1] for r in rows], [r[2] for r in rows], unit='deg')
    i, j, sep, _ = search_around_sky(sky(targets), sky(catalog), radius*u.arcsec)
    return sorted([(targets[x][0], catalog[y][0], float(d)) for x, y, d in zip(i, j, sep.arcsec)],
                  key=lambda r: (r[0], r[2], r[1]))


def select_parents(m, a):
    start, end = getattr(a, 'start', None), getattr(a, 'end', None)
    require(start is None or end is None or start <= end, 'Reversed time interval')
    selected = {}
    for key, parent in m['parents'].items():
        row = observation(key, parent)
        def matches(field, options):
            def norm(s):
                return str(int(s)) if field == 'pid' and s.isdecimal() else s.upper()
            return not options or norm(row[field]) in map(norm, options)
        if not all(matches(k, getattr(a, k, None)) for k in ('pid', 'visit', 'detector', 'parent')):
            continue
        if not matches('band', a.filters):
            continue
        t = row['mjd']
        if start is not None and (t is None or t < start) or end is not None and (t is None or t > end):
            continue
        if getattr(a,'before',None) is not None and (t is None or t>=a.before):continue
        hits = []
        for label, ra, dec in getattr(a, 'points', []):
            try:
                if coord.inside((ra, dec), row['region']):
                    hits.append(label)
            except (ValueError, IndexError):
                print('Warning: unresolved footprint:', key, label, file=sys.stderr)
        if getattr(a, 'points', []) and not hits:
            continue
        selected[key] = dict(row, targets='|'.join(hits))
    return selected


def geometry(row):
    import math
    parts = row['region'].upper().split()
    if parts[1:2] == ['ICRS']:
        del parts[1]
    if not parts or parts[0] not in ('POLYGON', 'CIRCLE'):
        print('Warning: missing or unsupported region:', row['parent'], file=sys.stderr)
        return None, []
    shape = parts[0].lower()
    coords = list(map(float, parts[1:]))
    valid = (len(coords) == 3 and 0 < coords[2] < 180 if shape == 'circle'
             else len(coords) >= 6 and not len(coords) % 2)
    require(valid and all(map(math.isfinite, coords)) and all(abs(d) <= 90 for d in coords[1::2]),
            'Invalid footprint')
    return shape, coords


def overview(rows, targets, path):
    import numpy as np
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 5), layout='constrained')
    timeline, sky = fig.subplots(1, 2)
    anchor = targets[0][1] if targets else None
    colors = {b: 'C' + str(i % 10) for i, b in enumerate(sorted({r['band'] for r in rows}))}
    for row in rows:
        color = colors[row['band']]
        if row['mjd'] is not None:
            timeline.scatter(row['mjd'], row['band'], color=color)
        shape, c = geometry(row)
        if not shape:
            continue
        if anchor is None:
            anchor = c[0]
        if shape == 'circle':
            ring = SkyCoord(*c[:2], unit='deg').directional_offset_by(np.linspace(0, 360, 181)*u.deg, c[2]*u.deg)
        else:
            ring = SkyCoord(c[::2]+c[:1], c[1::2]+c[1:2], unit='deg')
        sky.plot(ring.ra.wrap_at((anchor+180)*u.deg).deg, ring.dec.deg, color=color, alpha=.7)
    for label, ra, dec in targets:
        sky.plot((ra-anchor+180)%360-180+anchor, dec, 'k+')
    timeline.set(title='Exposure starts', xlabel='MJD (UTC)', ylabel='Band')
    timeline.ticklabel_format(axis='x', useOffset=False)
    sky.set(title='Parent footprints', xlabel='Wrapped RA (deg)', ylabel='Dec (deg)')
    sky.invert_xaxis()
    with path.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=140)


def export_views(a, jobs, m):
    ids = {k for f, _ in jobs for k in f['parents']}
    rows = sorted((r for k, r in a.selected.items() if k in ids),
                  key=lambda r: (r['mjd'] is None, r['mjd'] or 0, r['parent']))
    if a.timeline:
        with a.timeline.open('x', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, 'parent pid visit detector band start mjd targets region'.split())
            writer.writeheader()
            writer.writerows(rows)
    if a.footprints:
        with a.footprints.open('x', encoding='utf8') as stream:
            print('# Region file format: DS9 version 4.1\nicrs', file=stream)
            for row in rows:
                shape, coords = geometry(row)
                if shape:
                    print(shape + '(' + ','.join(map(str, coords)) + ') # text={' + row['parent'] + '}', file=stream)
    if a.overview:
        overview(rows, a.points, a.overview)
    if a.catalog:
        require(a.points or m.get('position'), 'For PID manifests add --targets when crossmatching')
        targets = a.points or [('manifest', *coord.validate(*m['position']))]
        pairs = crossmatch(targets, positions(a.catalog), a.radius)
        with a.matches.open('x', newline='', encoding='utf8') as stream:
            w = csv.writer(stream)
            w.writerow(['target_id', 'catalog_id', 'separation_arcsec'])
            w.writerows(pairs)

def choose(m, a):
    a.selected = select_parents(m, a)
    require(all(1 <= i <= len(m['files']) for i in a.ids or []), 'ID outside this inventory')
    jobs = []
    for f in m['files']:
        if ((not a.ids or f['id'] in a.ids) and (not a.level or f['level'].upper() in a.level) and
                (not a.kind or f['kind'].lower() in a.kind) and
                set(a.selected).intersection(f['parents'])):
            jobs.append((f, a.out / relative(m, f)))
    if a.download:
        require(jobs, 'No matching files')
        require(a.all == (len(jobs) == len(m['files'])), 'Use --all exactly when transferring the entire inventory')
        require(all(f['size'] for f, _ in jobs), 'Cannot transfer unknown sizes')
    return jobs


def paths(path):
    require('..' not in path.parts and not any(p.is_symlink() for p in path.parents), 'Unsafe output directory')
    siblings = [path.with_name(path.name + suffix) for suffix in ('.part', '.state.json', '.lock')]
    for p in [path, *siblings]:
        require(not p.is_symlink() and (not p.exists() or p.is_file() and p.stat().st_nlink == 1),
                'Unsafe output file')
    return siblings


def hashes(path, n):
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open('rb') as stream:
        while n:
            block = stream.read(min(n, CHUNK))
            require(block, 'Truncated cache')
            sha.update(block)
            md5.update(block)
            n -= len(block)
    return sha, md5


def identity(f):
    # IDs change when unrelated products enter or leave the inventory.
    return digest({k: v for k, v in f.items() if k != 'id'})


def inspect(f, path):
    part, state, _ = paths(path)
    if not state.exists():
        if path.exists():
            require(not part.exists() and path.stat().st_size == f['size'] and f.get('sha256') and
                    hashes(path, f['size'])[0].hexdigest() == f['sha256'], 'Unverified existing file; refusing overwrite')
            return 'cached', f['size'], {}
        require(not part.exists(), 'Untracked partial file')
        return 'new', 0, {}
    meta = json.loads(state.read_bytes())
    n = meta['bytes']
    require(meta['identity'] == identity(f) and type(n) is int and 0 <= n <= f['size'] and
            re.fullmatch(r'"[A-Za-z0-9._-]+"', meta['etag']), 'Invalid checkpoint identity or version')
    final = path.exists()
    source = path if final else part
    require(not (final and part.exists()) and n <= source.stat().st_size <= f['size'] and
            (not final or n == f['size'] and meta['verified'] is True and
             meta['sha256'] == f.get('sha256', meta['sha256'])) and
            hashes(source, n)[0].hexdigest() == meta['sha256'], 'Cache size or checksum mismatch')
    return ('cached' if final else 'partial'), n, meta


def checkpoint(state, meta):
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=state.parent, mode='w', delete=False) as tmp:
        json.dump(meta, tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, state)


class Exhausted(Invalid):
    """Only a spent retry budget may be skipped in a batch."""


class Transient(Invalid):
    """Retryable failure with a public, URL-free description."""


def check_status(response, expected):
    code = response.status_code
    if code != expected:
        error = Transient if code in (408, 429) or 500 <= code < 600 else Invalid
        raise error(f'HTTP {code}')


def product_url(session, f):
    with session.get(API, params={'product_name': f['uri']}, timeout=(8, 30), allow_redirects=False) as r:
        check_status(r, 200)
        require('json' in r.headers.get('Content-Type', '').lower(), 'MAST resolution failed')
        url = r.json()['url']
    return validate_origin(url, f)


def official_url(session, f):
    """Use Astroquery's Roman resolver, with a metadata-only anonymous transport."""
    from urllib.parse import quote
    from astroquery.mast import MastMissions
    uri = f['uri']
    require(f.get('access') == 'PUBLIC' and uri == coord.PREFIX + f['name'],
            'Expected a public Roman product')
    mission = 'roman_wfi'
    endpoint = 'https://mast.stsci.edu/search/roman_wfi/api/v0.1/retrieve_product?product_name=' + quote(uri, safe='')

    class Gateway:
        def request(self, method, url, **kwargs):
            require(method.lower() == 'get' and url == endpoint and kwargs.get('allow_redirects') is False,
                    'Unexpected Astroquery request; check installed version')
            with session.get(url, stream=True, allow_redirects=False, timeout=(8, 30)) as response:
                if response.status_code not in (302, 303, 307, 308):
                    check_status(response, 302)
                require(bool(response.headers.get('Location')), 'No Roman cloud location')
                return response

    client = MastMissions(mission=mission)
    # Keep the mission fixed: discovery otherwise makes an unrelated /docs request.
    client._available_missions = [mission]
    client._session = Gateway()
    result = client.get_cloud_uri_map(products=[uri], full_url=True, verbose=False)
    return validate_origin((result or {}).get(uri), f)


def validate_origin(url, f):
    require(isinstance(url, str) and url.startswith('https://') and '#' not in url
            and not re.search(r'[\x00-\x20\x7f]', url), 'Invalid storage transport')
    try:
        p = urlsplit(url)
    except ValueError:
        raise Invalid('Malformed storage origin') from None
    l1 = 'roman-hlpp-arch-stor-l1-ops.s3.us-east-1.amazonaws.com'
    dedicated = p.netloc in (l1, l1 + ':443')
    require(dedicated or re.fullmatch(r'stpubdata\.s3(?:[.-]us-east-1)?\.amazonaws\.com(?::443)?', p.netloc),
            'Unrecognized storage host or port')
    parts = unquote(p.path).split('/')
    require(parts[-1] == f['name'], 'Resolved filename differs from manifest')
    require(not re.search(r'%2f|%5c', p.path, re.I) and parts[0] == '' and
            all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+-]*', x) for x in parts[1:]), 'Unsafe storage path')
    if dedicated:
        require(f.get('level') == '1' and f.get('access') == 'PUBLIC' and f.get('kind') == 'uncal'
                and f['uri'] == coord.PREFIX + f['name'] and
                re.fullmatch(r'r[0-9]+_[0-9]+_wfi[0-9]{2}_[a-z0-9]+_uncal[.]asdf', f['name']),
                'Dedicated storage requires a public Roman L1 uncal product')
        require(len(parts) == 3 and len(parts[1]) <= 255, 'Unexpected L1 directory layout')
    else:
        require(parts[:3] == ['', 'roman', 'public'] and len(parts) >= 4, 'Unexpected public directory layout')
    return url


PUBLIC_BUCKET = 'https://stpubdata.s3.amazonaws.com/'


def public_key(f):
    """Narrow public product allowlist; never derive a key for L1 or private data."""
    name = f.get('name', '')
    if (f.get('access') != 'PUBLIC' or f.get('uri') != coord.PREFIX + name or
            type(f.get('size')) is not int or f['size'] <= 0):
        return None
    exposure = r'r([0-9]{5})[0-9]{14}_[0-9]{4}_wfi(?:0[1-9]|1[0-8])_f[0-9]{3}'
    mosaic = r'r([0-9]{5})_p_v[0-9]{14}_[0-9]{3}[mp][0-9]{2}x[0-9]+y[0-9]+_f[0-9]{3}'
    patterns = {('2', 'cal'): exposure + r'_cal\.asdf',
                ('3', 'coadd'): mosaic + r'_coadd\.asdf',
                ('4', 'cat'): '(?:' + exposure + '|' + mosaic + r')_cat\.parquet'}
    pattern = patterns.get((f.get('level'), f.get('kind')))
    match = pattern and re.fullmatch(pattern, name)
    if not match:
        return None
    program = int(next(g for g in match.groups() if g))
    if program:
        return f"roman/public/{program}/L{f['level']}/{name}"


def listed_object(session, key, size, prior):
    from xml.etree import ElementTree as ET
    params = {'list-type': '2', 'prefix': key, 'max-keys': 2}
    with session.get(PUBLIC_BUCKET, params=params, stream=True, timeout=(8, 20),
                     allow_redirects=False) as response:
        check_status(response, 200)
        raw = response.raw.read(65537)
    require(len(raw) <= 65536 and b'<!' not in raw, 'Invalid public listing')
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise Invalid('Malformed public listing') from None
    items = root.findall('{*}Contents')
    require(root.findtext('{*}Name') == 'stpubdata' and root.findtext('{*}Prefix') == key and
            root.findtext('{*}IsTruncated') == 'false' and len(items) == 1 and
            items[0].findtext('{*}Key') == key, 'Missing or ambiguous public object')
    tag = items[0].findtext('{*}ETag') or ''
    require(items[0].findtext('{*}Size') == str(size) and
            re.fullmatch(r'"[0-9a-f]{32}(?:-[0-9]+)?"', tag) and
            (not prior or prior == tag), 'Public size or ETag mismatch')
    return PUBLIC_BUCKET + key, tag


def probe_origin(session, f, previous):
    """Retry transient resolution errors without fetching product bytes."""
    from requests import exceptions as net
    for attempt in range(len(BACKOFF) + 1):
        try:
            return resolve_public(session, f, previous)
        except (net.SSLError, net.ProxyError):
            raise
        except (Transient, net.ConnectionError, net.Timeout, ConnectionError, TimeoutError) as exc:
            detail = str(exc) if isinstance(exc, Transient) else failure_detail(exc)
            stage = 'MAST resolution' if f.get('level') == '1' else 'origin resolution'
            if attempt == len(BACKOFF):
                raise Exhausted(f"ID {f['id']} {stage}: {detail}; retries exhausted") from None
            delay = BACKOFF[attempt]
            print(f"ID {f['id']} {stage}: {detail}; retry {attempt+1}/{len(BACKOFF)} in {delay}s",
                  file=sys.stderr, flush=True)
            time.sleep(delay)


def resolve_public(session, f, prior=None):
    """Only switch on a transient MAST resolution failure, never on a data GET."""
    from requests import exceptions as net
    mode = getattr(session, 'roman_resolver', 'auto')
    if mode == 'astroquery' or (mode == 'auto' and f.get('level') == '1'):
        try:
            return official_url(session, f), prior, 'MAST Astroquery'
        except (ImportError, AttributeError, TypeError) as exc:
            if mode == 'astroquery':
                raise Invalid('Need compatible Astroquery with Roman get_cloud_uri_map (tested 0.4.12)') from None
            print('Astroquery unavailable or incompatible; using MAST JSON resolver', file=sys.stderr)
    try:
        return product_url(session, f), prior, 'MAST'
    except (Transient, net.ConnectionError, net.Timeout, ConnectionError, TimeoutError) as exc:
        key = public_key(f)
        if not key or isinstance(exc, (net.SSLError, net.ProxyError)) or (isinstance(exc, Transient) and exc.args == ('HTTP 429',)):
            raise
    try:
        url, tag = listed_object(session, key, f['size'], prior)
        return url, tag, 'public S3 fallback'
    except Transient as exc:
        raise Transient(f'public listing: {exc}') from None
    except Invalid as exc:
        raise Invalid(f'public listing: {exc}') from None
    except Exception as exc:
        retryable = isinstance(exc, (net.ConnectionError, net.Timeout, ConnectionError, TimeoutError))
        error = Transient if retryable and not isinstance(exc, (net.SSLError, net.ProxyError)) else Invalid
        raise error('public listing: ' + failure_detail(exc)) from None


def amount(n):
    if n is None:
        return 'unknown'
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1000 or unit == 'TB':
            return f'{n:.0f} B' if unit == 'B' else f'{n:.2f} {unit}'
        n /= 1000


def query(pos, args):
    if args.verbose or args.legacy:
        return coord.search(pos)
    # Only suppress successful source statistics, never stderr or failures.
    log = io.StringIO()
    try:
        with redirect_stdout(log):
            result = coord.search(pos)
    except BaseException:
        print(log.getvalue(), end='')
        raise
    stats = {f'{src} {row}' for src, row in result.get('sources', {}).items()
             if row.get('ok') and not row.get('excluded')}
    for line in log.getvalue().splitlines():
        if line not in stats:
            print(line)
    return result


class Progress:
    def __init__(self, index, count, f, other, total):
        self.label = f"[{index}/{count}] {f['name']}"
        self.size, self.other, self.total = f['size'], other, total
        self.tty = sys.stdout.isatty()
        self.width = 0
        self.samples = deque()
        self.speed = '--/s'
        self.route = 'MAST'
        self.last = time.monotonic()
        # Keep the full name on a fixed line; only redraw ASCII counters.
        self.compact = (self.tty and os.environ.get('TERM', '') not in ('', 'dumb')
                        and len(self.label) < shutil.get_terminal_size().columns)
        print(self.label, flush=True)

    def counters(self, n):
        done = self.other + n
        return (f'File {amount(n)}/{amount(self.size)} {n*100/self.size:.1f}% | '
                f'Total {amount(done)}/{amount(self.total)} {done*100/self.total:.1f}% | {self.speed}'
                + (' S3' if self.route == 'public S3 fallback' else ' Astroquery' if self.route == 'MAST Astroquery' else ''))

    def update(self, n):
        now = time.monotonic()
        samples = self.samples
        first = not samples
        samples.append((now, n))
        while len(samples) > 2 and samples[1][0] <= now - 3:
            samples.popleft()
        start, offset = samples[0]
        if now > start:
            self.speed = amount((n - offset) / (now - start)) + '/s'
        if not self.tty:
            if now - self.last >= 10 and n < self.size:
                print(self.label, self.counters(n), flush=True)
                self.last = now
            return
        if not first and now - self.last < .2 and n < self.size:
            return
        self.last = now
        limit = max(0, shutil.get_terminal_size().columns - 1)
        line = self.counters(n)
        if len(line) > limit:
            line = (f'File {n*100/self.size:.1f}% | Total {amount(self.other+n)}/{amount(self.total)} '
                    f'{(self.other+n)*100/self.total:.1f}% | {self.speed}'
                    + (' S3' if self.route == 'public S3 fallback' else ' Astroquery' if self.route == 'MAST Astroquery' else ''))
        if len(line) > limit:
            line = f'F:{n*100//self.size}% T:{(self.other+n)*100//self.total}% {self.speed}'
        line = line[:limit]
        print('\r' + line.ljust(min(limit, self.width)), end='', flush=True)
        self.width = len(line)

    def clear(self):
        if self.width:
            print('\r' + ' ' * self.width + '\r', end='', flush=True)
            self.width = 0

    def retry(self):
        self.clear()
        self.samples.clear()
        self.speed = '--/s'
        self.compact = False  # A retry line now separates the label and counters.


def failure_detail(exc):
    # requests wraps socket errors in urllib3 exceptions, often inside args.
    # Never format exceptions, request objects, headers or response bodies.
    pending, seen = [exc], set()
    detail = type(exc).__name__
    while pending:
        cause = pending.pop()
        if not isinstance(cause, BaseException) or id(cause) in seen:
            continue
        seen.add(id(cause))
        if isinstance(cause, OSError) and type(cause.errno) is int:
            if cause is not exc:
                detail += ' / ' + type(cause).__name__
            return f'{detail} errno={cause.errno}'
        pending.extend((*cause.args, getattr(cause, 'reason', None), cause.__context__, cause.__cause__))
    return detail


def transfer(session, f, path, progress=None):
    import fcntl
    part, state, lock = paths(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(len(BACKOFF) + 1):
            try:
                return transfer_once(session, f, path, part, state, progress)
            except Transient as exc:
                if attempt == len(BACKOFF):
                    raise Exhausted(f"#{f['id']} {exc}; retries exhausted; rerun to resume") from None
                delay = BACKOFF[attempt]
                if progress:
                    progress.retry()
                print(f"#{f['id']} {exc}; retry {attempt+1}/{len(BACKOFF)} in {delay}s",
                      file=sys.stderr, flush=True)
                time.sleep(delay)


def transfer_once(session, f, path, part, state, progress):
    from requests import exceptions as net
    stage = 'cache'
    try:
        status, n, meta = inspect(f, path)
        if status == 'cached':
            return 'skipped'
        size = f['size']
        if n < size:
            headers = {'Range': f'bytes={n}-{size-1}', 'Accept-Encoding': 'identity'}
            stage = 'resolve'
            url, expected_tag, route = resolve_public(session, f, meta.get('etag'))
            if expected_tag:
                headers['If-Match'] = expected_tag
            if progress:
                progress.route = route
            stage = 'range'
            with session.get(url, stream=True, headers=headers,
                             timeout=(8, 90), allow_redirects=False) as r:
                check_status(r, 206)
                h = r.headers
                tag = h.get('ETag', '')
                require(h.get('Content-Range') == f'bytes {n}-{size-1}/{size}' and
                        h.get('Content-Length') == str(size-n) and h.get('Content-Encoding', 'identity') == 'identity' and
                        re.fullmatch(r'"[A-Za-z0-9._-]+"', tag) and (not expected_tag or tag == expected_tag),
                        'Range, size or ETag mismatch')
                stage = 'checkpoint'
                expected = h.get('x-amz-meta-content-md5') or tag.strip('"')
                if not meta:
                    part.touch(exist_ok=False)
                    meta = dict(identity=identity(f), etag=tag, md5=expected if re.fullmatch('[0-9a-fA-F]{32}', expected) else None,
                                bytes=0, sha256=hashlib.sha256().hexdigest(), verified=False)
                    checkpoint(state, meta)
                sha, _ = hashes(part, n)
                with part.open('r+b') as out:
                    out.seek(n)
                    out.truncate()
                    try:
                        if progress:
                            progress.update(n)
                        stage = 'stream'
                        for block in r.iter_content(CHUNK):
                            stage = 'write'
                            require(n + len(block) <= size, 'Oversized response')
                            out.write(block)
                            sha.update(block)
                            n += len(block)
                            if progress:
                                progress.update(n)
                            if n - meta['bytes'] >= 16 * CHUNK:
                                out.flush()
                                os.fsync(out.fileno())
                                meta.update(bytes=n, sha256=sha.hexdigest())
                                checkpoint(state, meta)
                            stage = 'stream'
                    finally:
                        previous = stage
                        stage = 'checkpoint'
                        out.flush()
                        os.fsync(out.fileno())
                        meta.update(bytes=n, sha256=sha.hexdigest())
                        checkpoint(state, meta)
                        stage = previous
            if n < size:
                raise Transient(f'Short response at {n}/{size} bytes')
        stage = 'verify'
        require(n == size == part.stat().st_size, 'Partial file size mismatch')
        sha, md5 = hashes(part, size)
        require(sha.hexdigest() == meta['sha256'] == f.get('sha256', meta['sha256']) and
                (not meta['md5'] or md5.hexdigest() == meta['md5'].lower()), 'Product checksum mismatch')
        with part.open('rb') as stream:
            head = stream.read(64)
        magic = {'.asdf': b'#ASDF', '.fits': b'SIMPLE  =', '.png': b'\x89PNG\r\n\x1a\n', '.jpg': b'\xff\xd8'}
        require(head.startswith(magic.get(path.suffix.lower(), b'')) and not head.lstrip().startswith(b'<'),
                'Unexpected product header')
        if path.suffix.lower() == '.json':
            json.loads(part.read_bytes())
        meta['verified'] = True
        checkpoint(state, meta)
        os.link(part, path)
        part.unlink()
        return 'verified'
    except Invalid as exc:
        raise type(exc)(f'{stage}: {exc}') from None
    except Exception as exc:
        retry = (stage in ('resolve', 'range', 'stream') and
                 isinstance(exc, (net.ConnectionError, net.Timeout, net.ChunkedEncodingError,
                                  ConnectionError, TimeoutError)) and
                 not isinstance(exc, (net.SSLError, net.ProxyError)))
        error = Transient if retry else Invalid
        raise error(f'{stage}: {failure_detail(exc)}') from None




IPAC = 'https://roman.ipac.caltech.edu/cycle1-approved-programs'
COMMISSION = 'https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets'


def program_id(value):
    if not re.fullmatch(r'[0-9]{1,5}', value) or not int(value):
        raise argparse.ArgumentTypeError('Expected a positive Roman PID of up to five digits')
    return str(int(value))


def parse_guide(url, html):
    from bs4 import BeautifulSoup
    from urllib.parse import urljoin
    soup = BeautifulSoup(html, 'html.parser')
    records = []
    for table in soup.select('table'):
        rows = table.select('tr')
        if not rows:
            continue
        headers = [x.get_text(' ', strip=True) for x in rows[0].select('td,th')]
        if url == IPAC and headers[:2] == ['ID', 'Program Title']:
            category = table.find_previous(class_='title')
            for tr in rows[1:]:
                pid, title, pi, kind = [x.get_text(' ', strip=True) for x in tr.select('td')]
                pid = program_id(pid)
                records.append(dict(pid=pid, source='Cycle 1 approved', title=title, pi_and_co_pis=pi,
                                    category=category.get_text(' ', strip=True) if category else '',
                                    program_type=kind, url=IPAC+'/'+pid))
        if url == COMMISSION and 'Program IDs' in headers and 'Visit List' in headers:
            category = ''
            for tr in rows[1:]:
                cells = tr.select('td')
                values = [x.get_text(' ', strip=True) for x in cells]
                if len(values) == len(headers):
                    category = values.pop(0)
                row = dict(zip(headers[1:], values, strict=True))
                def link(index):
                    a = cells[index].find('a', href=True)
                    return urljoin(url, a['href']) if a else ''
                for pid in re.split(r'[,;]\s*', row['Program IDs']):
                    records.append(dict(pid=program_id(pid.strip()), source='Commissioning',
                        title=row['Dataset'], category=category, dataset=row['Dataset ID'],
                        targets=row['Target / Field'], dates=row['Observing Dates'],
                        elements=row['Spectral Elements'], dataset_pids=row['Program IDs'],
                        url=link(-len(headers)+1) or url, visits_url=link(-1)))
    if not records:
        raise Invalid('Unrecognized program table')
    return records


def program_guide(pids, details):
    import requests
    from bs4 import BeautifulSoup
    records, gaps = {}, []
    with requests.Session() as s:
        s.trust_env = False
        def fetch(url):
            response = s.get(url, timeout=(8, 25))
            response.raise_for_status()
            return response.content
        for url in (COMMISSION, IPAC):
            try:
                rows = parse_guide(url, fetch(url))
            except Exception as e:
                gaps.append(f'{url}: {type(e).__name__}')
                continue
            for row in rows:
                pid = row['pid']
                if pids and pid not in pids:
                    continue
                records.setdefault(pid, []).append(row)
                if details and url == IPAC:
                    try:
                        page = BeautifulSoup(fetch(row['url']), 'html.parser')
                        fields = {tr.th.get_text(' ',strip=True): tr.td.get_text(' ',strip=True)
                                  for tr in page.select('tr') if tr.th and tr.td}
                        require(fields.get('Program ID') == pid and fields.get('Abstract'), 'Detail mismatch')
                        row.update(abstract=fields['Abstract'], pi=fields.get('Principal Investigator',''),
                                   institution=fields.get('PI Institution',''), cois=fields.get('Co-Investigators',''))
                    except Exception as e:
                        gaps.append(f'IPAC {pid}: {type(e).__name__}')
    return records, gaps


def inventory_scope(m):
    if m.get('source') in ('wfi', 'caom'):
        print('PID inventory:', m['source'].upper(), 'only; not a combined PID census.', file=sys.stderr)


def program_query(pids, inventory, **options):
    if __package__:
        from .roman_programs import search
    else:
        from roman_programs import search
    m = search(pids, inventory=inventory, **options)
    m['query_pids'] = pids
    require(not pids or all(observation(k,v)['pid'].lstrip('0') in pids for k,v in m['parents'].items()),
            'Unexpected or missing PID in archive result')
    return m


def epoch_anchor(region):
    # A fixed point per small sky cell, verified inside every contributing footprint.
    import math
    parts = region.upper().replace('ICRS','').split()
    if not parts or parts[0] not in ('CIRCLE','POLYGON'):
        return None
    values = list(map(float,parts[1:]))
    if parts[0]=='CIRCLE':
        ra, dec, _ = values
    else:
        xyz = [(math.cos(b)*math.cos(l),math.cos(b)*math.sin(l),math.sin(b))
               for l,b in zip(map(math.radians,values[::2]),map(math.radians,values[1::2]),strict=True)]
        x,y,z = map(sum,zip(*xyz))
        ra,dec = math.degrees(math.atan2(y,x)), math.degrees(math.atan2(z,math.hypot(x,y)))
    center = (round(ra*40)/40 % 360, round(dec*40)/40)
    if coord.inside(center,region):
        return center
    return (ra%360,dec) if coord.inside((ra,dec),region) else None


def program_rows(m, guide, a):
    from collections import defaultdict
    groups = defaultdict(list)
    selected = select_parents(m,a)
    for key, row in selected.items():
        pid = row['pid'].lstrip('0')
        if not pid.isdecimal():
            continue
        parent = m['parents'][key]
        sources = [parent, *parent.get('indices',{}).values()]
        def pick(*keys):
            return next((str(d[k]) for d in sources for k in keys if d.get(k) not in (None,'')), '')
        groups[pid].append(dict(row, pid=pid,target=pick('target_name','target','targname'),
            title=pick('proposal_title','program_title'), observation_title=pick('obs_title'), pi=pick('proposal_pi','pi','pi_name'),
            ra=pick('s_ra','ra','ra_center','target_ra'), dec=pick('s_dec','dec','dec_center','target_dec'),
            access=pick('access','dataRights'), category=pick('program_category','proposal_type'), indices='|'.join(parent.get('indices',{}))))
    products = defaultdict(list)
    for f in m['files']:
        for pid in {selected[k]['pid'].lstrip('0') for k in f['parents'] if k in selected}:
            products[pid].append(f)
    results, observations = [], []
    for pid in sorted(set(groups)|set(guide)|set(a.pid or []),key=int):
        if a.pid and pid not in a.pid:
            continue
        rows, entries = groups[pid], guide.get(pid,[])
        if not rows and (a.filters or a.visit or a.detector or a.start is not None or a.end is not None):
            continue
        def combine(key, items):
            return ' | '.join(sorted({str(r[key]) for r in items if r.get(key)}))
        anchors = defaultdict(dict)
        exposures, visits, times = set(), set(), []
        for row in rows:
            match = re.match(r'^[rR](\d{19})_(\d{4})(?:_|$)',row['parent'])
            visit = match[1] if match else row['visit']
            if visit:
                visits.add(visit)
            if match:
                exposures.add(match.groups())
            t = row['mjd']
            if t is None:
                continue
            times.append(t)
            if not match or not re.fullmatch(r'F[0-9]{3}',row['band']):
                continue
            try:
                anchor = epoch_anchor(row['region'])
            except (ValueError,IndexError,TypeError,AttributeError):
                continue
            if anchor:
                d = anchors[(row['band'],*anchor)]
                d[visit] = min(t,d.get(visit,t))
        best, location = 0, None
        for point, dates in anchors.items():
            last, count = float('-inf'), 0
            for t in sorted(dates.values()):
                if t-last >= 1.0:
                    count += 1
                    last = t
            if count > best:
                best, location = count, point
        if a.min_epochs and best < a.min_epochs:
            continue
        files = products[pid]
        info = dict(pid=pid, archive='INDEXED' if rows else ('NOT_QUERIED' if a.guide_only else 'UNRESOLVED' if m.get('gaps') else 'NOT_IN_SELECTION'),
                    title=combine('title', entries+rows), pi=combine('pi',entries+rows) or combine('pi_and_co_pis',entries),
                    category=combine('category',entries+rows), targets=combine('target',rows) or combine('targets',entries),
                    access=combine('access',rows), filters=combine('band',rows), detectors=combine('detector',rows), parent_rows=None if a.guide_only else len(rows),
                    visits=len(visits) or None, recognized_exposures=len(exposures) or None, first_mjd=min(times,default=None),
                    last_mjd=max(times,default=None), epochs_lower_bound=best or None, epoch_band_ra_dec=location,
                    listed_products=len(files) if files else None, known_bytes=sum(f['size'] or 0 for f in files) if files else None,
                    unknown_sizes=sum(f['size'] is None for f in files) if files else None,
                    levels=combine('level',files), official=entries)
        text = [info[k] for k in ('pid','title','pi','category','targets','filters')]
        text.extend(str(v) for item in entries for v in item.values())
        text.extend(r['observation_title'] for r in rows)
        if a.keyword and a.keyword.casefold() not in ' '.join(text).casefold():
            continue
        results.append(info)
        observations.extend(rows)
    return results, observations


def report_programs(a):
    from datetime import datetime, timezone
    require(not any((a.position,a.download,a.check_origin,a.all,a.batch,a.ids,a.kind,a.level,
                     a.targets,a.timeline,a.footprints,a.catalog,a.matches,a.overview,a.parent,a.save)),
            'Program reports: use --out NEW_DIR; omit product, position and transfer options')
    require(not a.info or a.pid, '--info requires --pid')
    require(not a.min_epochs or a.min_epochs > 0, 'Invalid epoch count')
    require(not a.guide_only or not (a.manifest or a.min_epochs or a.start is not None or
            a.end is not None or a.visit or a.filters or a.detector), 'Guide-only has no archive fields')
    dest = a.out if a.out is not None else Path('Roman_Programs')
    if a.out is None and dest.exists():
        dest = Path('Roman_Programs_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    require(not os.path.lexists(dest), 'Use a new --out directory for program reports')
    if a.manifest:
        m = load(json.loads(a.manifest.expanduser().read_bytes()))
        inventory_scope(m)
    elif a.guide_only:
        m = dict(parents={},files=[],gaps=[],sources={})
    else:
        m = program_query(a.pid,False)
    guide, failures = ({},[]) if a.archive_only or a.manifest else program_guide(a.pid,a.info)
    rows, observations = program_rows(m,guide,a)
    gaps = m.get('gaps',[])+failures
    summary = dict(utc=datetime.now(timezone.utc).isoformat(), archive_utc=m.get('utc'),
                   scope='manifest' if a.manifest else 'guide' if a.guide_only else 'archive' if a.archive_only else 'combined',
                   source=m.get('source'), sources=m.get('sources',{}), gaps=gaps, overlap=m.get('overlap',{}),
                   programs=rows, selection=vars(a))
    dest.mkdir(parents=True)
    with (dest/'programs.json').open('x',encoding='utf8') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)
    def table(name, items, empty):
        with (dest/name).open('x',encoding='utf8',newline='') as f:
            cols = list(dict.fromkeys(k for item in items for k in item if k!='official')) or empty
            w = csv.DictWriter(f,cols,extrasaction='ignore')
            w.writeheader()
            w.writerows(items)
    table('programs.csv', rows, ['pid','archive','title'])
    table('observations.csv', observations, ['pid','parent','band'])
    table('official.csv',[entry for row in rows for entry in row['official']],['pid','source','url'])
    print(f'Programs: {len(rows)} | Parent rows: {len(observations)} | Gaps: {len(gaps)} | {dest}')
    for row in (rows if a.verbose or a.info else rows[:12]):
        print(row['pid'],row['archive'],row['filters'][:50],(row['title'] or row['targets'])[:100],sep=' | ')
        if a.info:
            print('  PI / co-PIs:', row['pi'] or 'unknown', '| Targets:',row['targets'] or 'unknown',
                  '| Visits:',row['visits'] or 'unknown','| Same-band epochs (lower bound):',row['epochs_lower_bound'] or 'unknown')
            for item in row['official']:
                print(' ',item['source'],item['title'],item['url'])
                if item.get('abstract'):
                    print(item['abstract'])
    if gaps:
        print('Partial report; inspect programs.json before interpreting coverage.',file=sys.stderr)
        return 1
    return 0 if rows and (not a.info or all(x['official'] or x['parent_rows'] for x in rows)) else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog='roman.py archive', description=__doc__, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="""Examples:
  python roman.py archive                       # last completed UTC day
  python roman.py archive YYYY-MM-DD [YYYY-MM-DD] --verbose
  python roman.py archive 2026-12-20 -h         # UTC report options
  python roman.py archive 2026-12-20 --source caom
  python roman.py archive --read Daily_test --verbose
  python roman.py archive target.json --level 2 --kind cal --link --from /mounted/data
  python roman.py archive --mounted [--pid 1098]  # mounted inventory only; see --mounted -h
  python roman.py archive --list-pids --out programs
  python roman.py archive --pid 1043 --info --out info1043
  python roman.py archive --pid 1043 1087 --level 2 --kind cal --save kepler.json --plan
  python roman.py archive 267.278701 -27.542513 --save archive.json
  python roman.py archive --manifest archive.json --level 2 4 --kind cal cat --filters F158 F213 --plan
  python roman.py archive --manifest archive.json --ids 1 3 --out ./data --download
Coordinates or PIDs query metadata. Only a frozen manifest plus --download can transfer files.
Use --all as well for an intentional full transfer. Reuse --out to resume.""")
    p.add_argument('position', nargs='*', metavar='DEG', type=coord.coordinate_float, help='ICRS RA DEC in degrees')
    p.add_argument('--save', type=Path, help='Write full JSON, CSV and summary CSV before selection; PID queries auto-resume successful batches after rechecking indices; gaps use a separate partial name')
    p.add_argument('--source', choices=('wfi','caom','both'), help='Live PID inventory only: parent indices (default both); single-index counts are limited to that index')
    p.add_argument('--workers', type=int, choices=range(1, 9), help='PID product metadata only (default 4; 1 serial); progress and ETA on stderr')
    p.add_argument('--resolver', choices=['auto','astroquery','legacy'], default='auto',
                   help='Origin resolution: auto prefers Astroquery for L1; legacy uses MAST JSON')
    p.add_argument('--manifest', type=Path, help='Read a frozen inventory without querying the archive')
    for key, convert in [('level', str.upper), ('kind', str.lower), ('filters', str.upper), ('ids', int)]:
        p.add_argument('--' + key, nargs='+', type=convert, action='extend')
    p.add_argument('--out', type=Path, help='Data root or NEW report directory (default Roman_Programs)')
    p.add_argument('--keep-going', action='store_true', help='Continue after exhausted transient retries; still exit nonzero')
    p.add_argument('--all', action='store_true', help='Confirm transfer of every listed product')
    display = p.add_mutually_exclusive_group()
    display.add_argument('--verbose', action='store_true', help='Show source statistics and individual inventory rows')
    display.add_argument('--legacy', action='store_true', help='Old byte counts and per-ID output for scripts; no live progress')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--check-origin', action='store_true', help='Resolve selected manifest IDs online without requesting file bytes or showing URLs')
    mode.add_argument('--plan', action='store_true', help='Preview only (default)')
    mode.add_argument('--download', action='store_true', help='Transfer selected manifest entries')
    mode.add_argument('--link',dest='access',action='store_const',const='link',help='Link readable mounted files only; never download')
    mode.add_argument('--cloud',dest='access',action='store_const',const='cloud',help='Save public L2 cal/L3 coadd S3 references offline')
    mode.add_argument('--access',choices=['auto','link','cloud'],help='auto: reuse files, link from approved roots, then save supported references')
    p.add_argument('--from',dest='roots',action='append',type=Path,help='Source root (repeatable; defaults to ROMAN_LINK_ROOT, then /s3/stpubdata on Nexus)')
    p.add_argument('--repair',action='store_true',help='Repair only indexed broken links from a new source root')
    p.add_argument('--cloud-meta',action='store_true',help='Explicit S3 range read of ASDF tree keys with --cloud and --ids')
    listing = p.add_mutually_exclusive_group()
    listing.add_argument('--list-pids',action='store_true',help='List indexed and documented programs; may scan all metadata')
    listing.add_argument('--info',action='store_true',help='Describe selected --pid programs, including official details')
    scope = p.add_mutually_exclusive_group()
    scope.add_argument('--guide-only',action='store_true',help='Read only IPAC Cycle 1 and STScI commissioning descriptions')
    scope.add_argument('--archive-only',action='store_true',help='Skip official descriptive pages')
    p.add_argument('--keyword',help='Case-insensitive report text filter')
    p.add_argument('--min-epochs',type=int,help='Minimum verified same-point same-band visits separated by >=1 day')
    p.add_argument('--pid',nargs='+',action='extend',type=program_id,help='Query one or more PIDs directly or filter a coordinate/manifest selection')
    for key in ('visit', 'detector', 'parent'):
        p.add_argument('--' + key, nargs='+', action='extend')
    for key in ('start', 'end'):
        p.add_argument('--' + key, type=mjd, help='Inclusive UTC ISO or MJD')
    p.add_argument('--batch',type=Path,help='Query metadata for each id,ra,dec CSV row; --out must be new')
    p.add_argument('--targets', type=Path, help='Offline CSV: id,ra,dec (degrees)')
    p.add_argument('--timeline', type=Path, help='Selected observations CSV')
    p.add_argument('--overview', type=Path, help='Time and footprint PNG')
    p.add_argument('--footprints', type=Path, help='Selected DS9 regions')
    p.add_argument('--catalog', type=Path, help='Local CSV: id,ra,dec')
    p.add_argument('--matches', type=Path, help='All nearby pairs CSV')
    p.add_argument('--radius', type=float, default=1., help='Match radius in arcsec')
    p.add_argument('--before',type=mjd,help='Exclusive UTC end, used by --date START [END]')
    a = p.parse_args(argv)
    if a.repair and a.access!='link':p.error('--repair requires --link')
    if a.access and (a.timeline or a.overview or a.footprints or a.matches):p.error('Export separately from access selection')
    if a.access and (not a.manifest or a.batch or a.list_pids or a.info):p.error('Access modes require a frozen manifest')
    if a.roots and a.access not in ('auto','link'):p.error('--from requires --link or --access auto')
    if a.cloud_meta and (a.access!='cloud' or not a.ids):p.error('--cloud-meta requires --cloud and explicit IDs')
    live_pid = a.pid and not (a.position or a.manifest or a.info or a.list_pids or a.batch)
    if a.source is not None and (not live_pid or a.download or a.check_origin or a.targets or a.all):
        p.error('--source requires a live PID inventory (--pid without coordinates, manifest, batch, report or transfer)')
    if a.workers is not None and not live_pid:
        p.error('--workers requires a live PID inventory')
    if a.keep_going and not a.download:
        p.error("--keep-going requires --download")
    if a.pid:
        a.pid = list(dict.fromkeys(a.pid))
    if a.list_pids or a.info:
        try:
            if a.min_epochs is not None and a.min_epochs < 1:
                raise Invalid('Use a positive --min-epochs')
            if a.out is not None:
                a.out = a.out.expanduser()
            return report_programs(a)
        except Invalid as exc:
            print('Error:',exc,file=sys.stderr)
            return 1
        except Exception as exc:
            print('Program report failed:',failure_detail(exc),file=sys.stderr)
            return 1
    if a.keyword or a.min_epochs is not None or a.guide_only or a.archive_only:
        p.error('Report options require --list-pids or --info')
    a.out = a.out or Path('data')
    if a.check_origin and (not a.manifest or not a.ids or a.batch):
        p.error('--check-origin requires --manifest and --ids')
    if a.batch and a.before is not None:p.error('--batch does not accept --before')
    if a.batch:
        if any((a.download,a.manifest,a.save,a.position,a.targets,a.filters,a.level,a.kind,a.ids,a.all,a.timeline,
                a.catalog,a.matches,a.pid,a.visit,a.detector,a.parent,a.start is not None,a.end is not None,a.overview,a.footprints)):
            p.error('--batch queries metadata only; use --out and filter the resulting manifests separately')
        points=positions(a.batch);a.out.mkdir(parents=True)
        failed=False
        with (a.out/'batch.csv').open('x',newline='') as stream:
            w=csv.writer(stream);w.writerow(['id','ra','dec','manifest','products','gaps','status'])
            for i,(label,ra,dec) in enumerate(points,1):
                path=a.out/f'target_{i:05d}.json'
                try:
                    data=query((ra,dec),a);save(freeze(data),path)
                    gaps=len(data['gaps']);failed |= bool(gaps)
                    w.writerow([label,ra,dec,path.name,len(data['files']),gaps,'PARTIAL' if gaps else 'COMPLETE'])
                except Exception as exc:
                    failed=True;w.writerow([label,ra,dec,'','','',type(exc).__name__])
                stream.flush()
        return int(failed)
    if a.targets and not a.manifest:
        p.error('--targets requires --manifest')
    if bool(a.catalog) != bool(a.matches):
        p.error('Supply both --catalog and --matches')
    a.out = a.out.expanduser()
    try:
        if a.manifest:
            require(not a.position and not a.save, 'Do not combine --manifest with coordinates or --save')
            doc = json.loads(a.manifest.expanduser().read_bytes())
        else:
            require(not a.download, '--download requires --manifest')
            if not a.position and a.pid:
                if __package__:
                    from .roman_inventory import Inventory
                else:
                    from roman_inventory import Inventory
                if a.save:
                    a.save = a.save.expanduser()
                    check_destination(a.save)
                source = a.source or 'both'
                runner = Inventory(a.save, a.workers or 4, a.legacy, source=source)
                doc = freeze(program_query(a.pid, True, runner=runner, source=source))
                payload = doc['payload']
                complete = not payload['gaps'] and set(a.pid) <= {v['pid'] for v in payload['parents'].values()}
                if a.save and not complete:
                    a.save = a.save.with_name(f'{a.save.stem}.partial-{time.time_ns()}.json')
                    print('Incomplete inventory; saving', a.save, '| rerun original command', file=sys.stderr)
            else:
                require(len(a.position) == 2, 'Supply RA DEC or --pid')
                doc = freeze(query(coord.validate(*a.position), a))
            if a.save:
                save(doc, a.save.expanduser())
                if live_pid and complete:
                    runner.cleanup()
        m = load(doc)
        inventory_scope(m)
        if live_pid:
            for pid, stats in m['sources'].get('WFI', {}).get('queries', {}).items():
                if stats.get('error'):
                    print('WFI PID', pid, stats['error'], file=sys.stderr)
        if m.get('query_pids'):
            absent = set(m['query_pids']) - {observation(k,v)['pid'].lstrip('0') for k,v in m['parents'].items()}
            if absent:
                print('No confirmed public parent rows for PID:', ', '.join(sorted(absent)), file=sys.stderr)
            if a.download and a.all:
                require(not absent and not m.get('gaps'), 'Incomplete PID inventory; resolve gaps before full transfer')
            if not a.download and not a.check_origin:
                print('PID:', ','.join(m['query_pids']), '| Parents:', len(m['parents']), '| Indices:', m.get('overlap',{}))
        if m.get('gaps'):
            print(f"Warning: {len(m['gaps'])} archive gaps; coverage may be incomplete", file=sys.stderr)
        a.points = positions(a.targets) if a.targets else []
        jobs = choose(m, a)
        if a.access:
            from roman_access import prepare
            return prepare(a,m,jobs)
        export_views(a, jobs, m)
        total = received = ready = unknown = errors = 0
        pending = []
        probes = []
        for f, path in jobs:
            size = f['size']
            total += size or 0
            unknown += size is None
            try:
                status, n, meta = inspect(f, path)
                if a.check_origin:
                    probes.append((f, n, meta.get('etag')))
            except (OSError, ValueError, KeyError, TypeError):
                status, n = 'unsafe or unverified cache', 0
                errors += 1
            received += n
            ready += status == 'cached'
            if status != 'cached':
                pending.append((f, path, n))
            if a.legacy:
                print(f"#{f['id']} {relative(m, f)} {f['kind']} {size or 'unknown'} B {status} {n} B")
            elif a.verbose or status == 'unsafe or unverified cache':
                print(f"#{f['id']} {relative(m, f)} {f['kind']} {amount(size)} {status} {amount(n)}",
                      file=sys.stderr if status == 'unsafe or unverified cache' else sys.stdout)
        if a.legacy or a.verbose:
            fmt = (lambda n: f'{n} B') if a.legacy else amount
            print(f'Selected {len(jobs)}/{len(m["files"])} | known size {fmt(total)} | unknown {unknown} | '
                  f'cached {ready} | verified {fmt(received)} | known remaining {fmt(total-received)} | errors {errors}')
        else:
            extra = f' + {unknown} unknown sizes' if unknown else ''
            print(f'Selected {len(jobs)}/{len(m["files"])} | {amount(total)}{extra} | '
                  f'Cached {ready} | Remaining {amount(total-received)}{extra}', flush=True)
            if a.save:
                print('Details:', a.save.with_suffix('.csv'), '|', a.save.stem + '_summary.csv')
        require(not errors, 'Resolve local cache errors before transfer')
        if a.check_origin:
            require(jobs, 'No matching files')
            with coord.public_session() as session:
                session.roman_resolver = a.resolver
                unresolved = []
                for f, offset, previous in probes:
                    print('Checking ID', f['id'], flush=True)
                    try:
                        url, tag, route = probe_origin(session, f, previous)
                    except Exhausted as exc:
                        print(exc, file=sys.stderr, flush=True)
                        unresolved.append(str(f['id']))
                        continue
                    if route == 'public S3 fallback':
                        size = f['size']
                        start = offset if offset < size else 0
                        headers = {'Range': f'bytes={start}-{size-1}', 'If-Match': tag}
                        with session.head(url, headers=headers, timeout=(8, 20), allow_redirects=False) as r:
                            check_status(r, 206)
                            require(r.headers.get('ETag') == tag and
                                    r.headers.get('Content-Length') == str(size-start) and
                                    r.headers.get('Content-Range') == f'bytes {start}-{size-1}/{size}',
                                    'Public HEAD range or version mismatch')
                        route += f' (HEAD 206, offset {start})'
                    print('Accepted HTTPS origin:', urlsplit(url).hostname, route,
                          'filename matches; no file bytes requested')
                if unresolved:
                    raise Invalid('Unresolved IDs: ' + ', '.join(unresolved))
        if a.download and pending:
            failed = []
            with coord.public_session() as session:
                session.roman_resolver = a.resolver
                for index, (f, path, offset) in enumerate(pending, 1):
                    progress = None if a.legacy else Progress(index, len(pending), f, received - offset, total)
                    try:
                        status = transfer(session, f, path, progress)
                    except Exhausted as exc:
                        if not a.keep_going:
                            raise
                        failed.append(f['id'])
                        received += inspect(f, path)[1] - offset
                        print(str(exc), file=sys.stderr, flush=True)
                        continue
                    finally:
                        if progress:
                            progress.clear()
                    if a.legacy:
                        print(f"#{f['id']} {status}")
                        continue
                    received += f['size'] - offset
                    if progress.compact and not a.verbose:
                        print('\033[1A\r\033[2K', end='', flush=True)
                    else:
                        print(status, progress.counters(f['size']), flush=True)
            if failed:
                raise Invalid('Incomplete batch; retry IDs: ' + ', '.join(map(str, failed)))
            if not a.legacy:
                print(f'Complete: {len(jobs)} files | {amount(total)} | {a.out}', flush=True)
        if not jobs and m.get('gaps'):raise Invalid('Incomplete inventory; coverage unresolved')
        if m.get('query_pids') and not a.download and (absent or m.get('gaps') or not jobs):
            return 1
        return 0 if jobs or not m['files'] else 1
    except Invalid as exc:
        print('Error:', exc, file=sys.stderr)
    except Exception as exc:
        # HTTP exceptions may contain signed query strings.
        print('Archive operation failed:', failure_detail(exc), file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())