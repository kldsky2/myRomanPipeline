"""Public Roman archive: query metadata or replay a frozen inventory offline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit, unquote

if __package__:
    from . import coord
else:
    import coord

API = 'https://mast.stsci.edu/search/roman/api/v0.1/get_product_dl_info'
CHUNK = 1024 * 1024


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


def save(doc, path):
    m = load(doc)
    table = path.with_suffix('.csv')
    summary = table.with_name(table.stem + '_summary.csv')
    require(path.suffix.lower() == '.json' and not any(os.path.lexists(p) for p in (path, table, summary)),
            'Use a new JSON name with unused CSV companions')
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = {}
    with path.open('x', encoding='utf8') as stream:
        json.dump(doc, stream, indent=2, ensure_ascii=False)
    with table.open('x', newline='', encoding='utf8') as stream:
        w = csv.writer(stream)
        w.writerow('id level kind filters size_bytes name uri parents access relative_path'.split())
        for f in m['files']:
            key = f['level'], f['kind'], '|'.join(bands(m, f))
            w.writerow([f['id'], *key, f['size'], f['name'], f['uri'], '|'.join(f['parents']),
                        f['access'], relative(m, f).as_posix()])
            counts = groups.setdefault(key, [0, 0, 0])
            counts[0] += 1
            counts[1] += f['size'] or 0
            counts[2] += f['size'] is None
    with summary.open('x', newline='', encoding='utf8') as stream:
        w = csv.writer(stream)
        w.writerow('level kind filters files known_bytes unknown_sizes'.split())
        for key in sorted(groups):
            w.writerow([*key, *groups[key]])


def choose(m, a):
    require(all(1 <= i <= len(m['files']) for i in a.ids or []), 'ID outside this inventory')
    jobs = []
    for f in m['files']:
        if ((not a.ids or f['id'] in a.ids) and (not a.level or f['level'].upper() in a.level) and
                (not a.kind or f['kind'].lower() in a.kind) and
                (not a.filters or set(a.filters).intersection(bands(m, f)))):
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


def product_url(session, f):
    with session.get(API, params={'product_name': f['uri']}, timeout=(8, 30), allow_redirects=False) as r:
        require(r.status_code == 200 and 'json' in r.headers.get('Content-Type', '').lower(), 'MAST resolution failed')
        url = r.json()['url']
    p = urlsplit(url)
    parts = unquote(p.path).split('/')
    require(url.startswith('https://') and not p.fragment and
            re.fullmatch(r'stpubdata\.s3(?:[.-]us-east-1)?\.amazonaws\.com(?::443)?', p.netloc) and
            parts[:3] == ['', 'roman', 'public'] and parts[-1] == f['name'] and
            all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+-]*', x) for x in parts[3:]),
            'Unexpected storage origin or product')
    return url


def transfer(session, f, path):
    import fcntl
    part, state, lock = paths(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status, n, meta = inspect(f, path)
        if status == 'cached':
            return 'skipped'
        size = f['size']
        if n < size:
            headers = {'Range': f'bytes={n}-{size-1}', 'Accept-Encoding': 'identity'}
            if meta:
                headers['If-Match'] = meta['etag']
            with session.get(product_url(session, f), stream=True, headers=headers,
                             timeout=(8, 90), allow_redirects=False) as r:
                h = r.headers
                tag = h.get('ETag', '')
                require(r.status_code == 206 and h.get('Content-Range') == f'bytes {n}-{size-1}/{size}' and
                        h.get('Content-Length') == str(size-n) and h.get('Content-Encoding', 'identity') == 'identity' and
                        re.fullmatch(r'"[A-Za-z0-9._-]+"', tag) and tag == meta.get('etag', tag),
                        'Range, size or ETag mismatch')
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
                        for block in r.iter_content(CHUNK):
                            require(n + len(block) <= size, 'Oversized response')
                            out.write(block)
                            sha.update(block)
                            n += len(block)
                            if n - meta['bytes'] >= 16 * CHUNK:
                                out.flush()
                                os.fsync(out.fileno())
                                meta.update(bytes=n, sha256=sha.hexdigest())
                                checkpoint(state, meta)
                    finally:
                        out.flush()
                        os.fsync(out.fileno())
                        meta.update(bytes=n, sha256=sha.hexdigest())
                        checkpoint(state, meta)
        require(n == size == part.stat().st_size, 'Short response; rerun to resume')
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="""Examples:
  python roman.py archive 267.278701 -27.542513 --save archive.json
  python roman.py archive --manifest archive.json --level 2 4 --kind cal cat --filters F158 F213 --plan
  python roman.py archive --manifest archive.json --ids 1 3 --out ./data --download
Coordinates query metadata. Only a frozen manifest plus --download can transfer files.
Use --all as well for an intentional full transfer. Reuse --out to resume.""")
    p.add_argument('position', nargs='*', metavar='DEG', type=coord.coordinate_float, help='ICRS RA DEC in degrees')
    p.add_argument('--save', type=Path, help='Write full JSON, CSV and summary CSV before selection')
    p.add_argument('--manifest', type=Path, help='Read a frozen inventory without querying the archive')
    for key, convert in [('level', str.upper), ('kind', str.lower), ('filters', str.upper), ('ids', int)]:
        p.add_argument('--' + key, nargs='+', type=convert, action='extend')
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--all', action='store_true', help='Confirm transfer of every listed product')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Preview only (default)')
    mode.add_argument('--download', action='store_true', help='Transfer selected manifest entries')
    a = p.parse_args(argv)
    a.out = a.out.expanduser()
    try:
        if a.manifest:
            require(not a.position and not a.save, 'Do not combine --manifest with coordinates or --save')
            doc = json.loads(a.manifest.expanduser().read_bytes())
        else:
            require(not a.download and len(a.position) == 2, 'Supply RA DEC; --download requires --manifest')
            doc = freeze(coord.search(coord.validate(*a.position)))
            if a.save:
                save(doc, a.save.expanduser())
        m = load(doc)
        if m.get('gaps'):
            print(f"Warning: {len(m['gaps'])} archive gaps; coverage may be incomplete", file=sys.stderr)
        jobs = choose(m, a)
        total = received = ready = unknown = errors = 0
        pending = []
        for f, path in jobs:
            size = f['size']
            total += size or 0
            unknown += size is None
            try:
                status, n, _ = inspect(f, path)
            except (OSError, ValueError, KeyError, TypeError):
                status, n = 'unsafe or unverified cache', 0
                errors += 1
            received += n
            ready += status == 'cached'
            if status != 'cached':
                pending.append((f, path))
            print(f"#{f['id']} {relative(m, f)} {f['kind']} {size or 'unknown'} B {status} {n} B")
        print(f'Selected {len(jobs)}/{len(m["files"])} | known size {total} B | unknown {unknown} | '
              f'cached {ready} | verified {received} B | known remaining {total-received} B | errors {errors}')
        require(not errors, 'Resolve local cache errors before transfer')
        if a.download and pending:
            with coord.public_session() as session:
                for f, path in pending:
                    print(f"#{f['id']} {transfer(session, f, path)}")
        if not jobs and m.get('gaps'):raise Invalid('Incomplete inventory; coverage unresolved')
        return 0 if jobs or not m['files'] else 1
    except Invalid as exc:
        print('Error:', exc, file=sys.stderr)
    except Exception as exc:
        # HTTP exceptions may contain signed query strings.
        print('Archive operation failed:', type(exc).__name__, file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
