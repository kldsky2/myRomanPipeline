"""Explicit Roman reference-data plans and isolated installs. No package imports or sync.

Roman desk candidate (2027-01-01): use the paired Roman notebook manifest
entries, not the version of the latest JWST engine, for Pandeia. Validate
HEAD independently; official provenance does not guarantee reachability.
Regression: roman_analysis python -B -m unittest test_doctor_refs (fixtures
only; neither live archive structure nor scientific compatibility verified).
"""
import base64
import contextlib
import gzip
import hashlib
import http.client
from importlib import metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import tarfile
import tempfile
from urllib.parse import urljoin, urlsplit

import roman_doctor_science as science


# Snapshot of STScI's Roman notebook manifest, not a URL inferred from a version.
MANIFEST = 'https://raw.githubusercontent.com/spacetelescope/roman_notebooks/main/refdata_dependencies.yaml'
BOX = 'https://stsci.box.com/shared/static/'
PACKAGES = {
    'stpsf': [('STPSF_PATH', 'stpsf-data', 'version.txt', BOX + '6bddlzcocmty1fsvfgpxrbo2s836z90j.gz')],
    'pandeia': [('pandeia_refdata', 'pandeia_data-2026.1-roman', 'VERSION_DATA',
                  BOX + 'j3rx9dz3e27oxd4o69vnccikwkgglnxe.gz'),
                 ('PSF_DIR', 'pandeia_psfs-2026.1-roman', 'VERSION_PSF',
                  BOX + 'qiib69fwu0l1lli5u2om7a9abt8xosgz.gz')],
}
MIB = 1024 ** 2
RESERVE = 128 * MIB
SERVER = science.SERVER


def _check_url(url, box):
    parts = urlsplit(url)
    host = parts.hostname or ''
    allowed = (host in ('stsci.box.com', 'stsci.app.box.com', 'app.box.com', 'box.com', 'boxcloud.com') or
               host.endswith('.boxcloud.com')) if box else host == urlsplit(SERVER).hostname
    if not allowed or parts.scheme != 'https' or parts.netloc != host or parts.fragment:
        raise ValueError('Untrusted reference URL or redirect')
    return parts


@contextlib.contextmanager
def _http(url, method, body=None, probe=False):
    # Keep HEAD as HEAD across redirects. Never send cookies, credentials or local paths.
    box = url.startswith(BOX)
    for _ in range(6):
        parts = _check_url(url, box)
        with contextlib.closing(http.client.HTTPSConnection(parts.hostname, timeout=25)) as conn:
            headers = {'Content-Type': 'application/json'} if body else {}
            if probe:
                headers['Range'] = 'bytes=0-0'
            conn.request(method, parts.path + ('?' + parts.query if parts.query else ''), body, headers)
            with conn.getresponse() as response:
                if method != 'POST' and response.status in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.getheader('Location') or '')
                    continue
                if response.status != 200 and not (probe and response.status == 206):
                    raise RuntimeError(f'{method} {parts.hostname}: HTTP {response.status}')
                if not body and 'html' in response.getheader('Content-Type', '').lower():
                    raise RuntimeError('HTML instead of reference data')
                yield response
                return
    raise RuntimeError('Too many redirects')


def _length(response):
    size = response.getheader('Content-Length')
    if size is None:
        return None
    if not size.isdecimal() or int(size) <= 0:
        raise ValueError('Invalid Content-Length')
    return int(size)


def _bounded(stream):
    raw = stream.read(32 * MIB + 1)
    if len(raw) > 32 * MIB:
        raise ValueError('Oversized CRDS metadata')
    return json.loads(raw)


def _decode(value):
    # crds.client.proxy.crds_decode, with an explicit decompression bound.
    if isinstance(value, dict) and 'crds_encoded' in value:
        data = base64.b64decode(value['crds_payload'], validate=True)
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            return _bounded(stream)
    return value


def _catalog():
    # crds.client.api.get_server_info / get_flex_uri / get_download_metadata.
    # Only server metadata. No bestrefs request, header upload, mappings or sync.
    body = dict(jsonrpc='1.0', method='get_server_info', params=[], id='roman-doctor')
    with _http(SERVER + '/json/get_server_info/roman-doctor/', 'POST', json.dumps(body).encode()) as response:
        rpc = _bounded(response)
    if rpc.get('error'):
        raise RuntimeError('Roman CRDS get_server_info failed')
    info = _decode(rpc['result'])
    urls = info['reference_url']
    base = urls.get('unchecked', urls)['roman'].rstrip('/') + '/'
    if _check_url(base, False).query:
        raise ValueError('Unexpected CRDS base URL')
    return base, _decode(info['download_metadata'])


def _roots():
    roots = set(science._paths().values())
    for key, value in os.environ.items():
        if value and (key in ('STPSF_PATH', 'STPSF_DATA', 'pandeia_refdata', 'PSF_DIR',
                              'PYSYN_CDBS', 'CRDS_DEFAULT_CACHE') or
                      re.fullmatch(r'CRDS_(MAP|REF|CFG|PICKLE)?PATH(_SINGLE)?', key)):
            roots.add(Path(value).expanduser())
    roots.add(Path.home() / 'data/stpsf-data')
    roots.update(Path.home() / 'refdata' / name for group in PACKAGES.values() for _, name, _, _ in group)
    return roots


def _destination(out, data):
    path = Path(out).expanduser()
    if path.exists() or path.is_symlink() or '..' in path.parts or not path.parent.is_dir():
        raise ValueError('--out must be a new directory under an existing parent')
    target = path.resolve()
    roots = _roots()
    if data is not None:
        roots.add(data)
    for root in roots:
        root = root.resolve()
        # Path comparisons alone miss case aliases on default macOS volumes.
        if (target.is_relative_to(root) or root.is_relative_to(target) or
                (root.is_dir() and any(parent.samefile(root) for parent in target.parents))):
            raise ValueError('--out overlaps input or reference cache: ' + str(root))
    return target


def _package_plan(kind, report):
    report['source'] = MANIFEST
    report['manifest_sha256_at_review'] = 'cf9af0f79d60b29b09a4daf61665f5b174caf9c63805f962804d580bbca20da1'
    if kind == 'pandeia':
        try:
            report['engine_version'] = metadata.version('pandeia.engine')
        except metadata.PackageNotFoundError:
            report['engine_version'] = None
        if report['engine_version'] != '2026.1':
            report['compatibility_warning'] = 'Engine not matched to Roman 2026.1. Reference files alone do not establish ETC readiness.'
    report['scope'] = ('Roman 2026.1 data + PSFs only; no Synphot, no engine compatibility check'
                       if kind == 'pandeia' else 'STScI notebook STPSF bundle (not WFI-only)')
    report['verification'] = 'HTTPS, transfer length when available, gzip CRC and structure; no published digest pinned'
    for key, name, marker, url in PACKAGES[kind]:
        paths = {Path.home() / 'refdata' / name}
        if key == 'STPSF_PATH':
            paths.add(Path.home() / 'data/stpsf-data')
            if os.getenv('STPSF_DATA'):
                paths.add(Path(os.environ['STPSF_DATA']).expanduser())
        if os.getenv(key):
            paths.add(Path(os.environ[key]).expanduser())
        for root in sorted({p.resolve() for p in paths}):
            size = sum(p.stat().st_size for p in science._walk(root, report['errors'])) if root.is_dir() else 0
            report['cache'].append(dict(variable=key, path=str(root), bytes=size,
                                        marker_present=(root / marker).is_file()))
        item = dict(name=name, url=url, bytes=None, variable=key, marker=marker)
        report['downloads'].append(item)
        try:
            with _http(url, 'HEAD') as response:
                item['bytes'] = _length(response)
        except Exception as head_error:
            # Box may reject HEAD on a valid signed download. Read at most one byte.
            try:
                with _http(url,'GET',probe=True) as response:
                    if response.status == 206:
                        match = re.fullmatch(r'bytes 0-0/([1-9]\d*)', response.getheader('Content-Range',''))
                        if not match:
                            raise RuntimeError('Invalid Content-Range')
                        item['bytes'] = int(match[1])
                    else:
                        item['bytes'] = _length(response)
                    if response.read(1) != b'\x1f':
                        raise RuntimeError('Not gzip')
                    item['probe'] = 'Range bytes=0-0'
            except Exception as exc:
                report['errors'].append(f'{name}: {head_error}; range: {exc}')


def _crds_plan(data, report):
    root = science._paths()['references'].expanduser().resolve()
    report.update(source=SERVER, scope='Recorded Roman WFI ASDF references only; no bestrefs, mappings, '
                  'context selection or sync. Output is a delta, not a self-contained cache.',
                  verification='CRDS size and SHA-1; ASDF signature', reference_root=str(root))
    scan = science.scan_data(data)
    errors = report['errors']
    errors.extend(scan['errors'])
    uses = {}
    for row in scan['files']:
        path = row['path']
        if row.get('error'):
            errors.append(f"{path}: {row['error']}")
            continue
        count = 0
        for role, value in row['references'].items():
            if value == 'INCOMPLETE':
                report.setdefault('unresolved_roles', []).append(dict(path=path,role=role,reason=value))
                continue
            if value in (None, '', 'N/A', 'OMIT'):
                continue
            name = value.removeprefix('crds://') if isinstance(value, str) else ''
            if not re.fullmatch(r'roman_wfi_[a-z0-9_]+\.asdf', name):
                errors.append(f'{path}: unsupported or unsafe reference in {role}')
                continue
            uses.setdefault(name, []).append(dict(path=path, role=role, context=row.get('context')))
            count += 1
        if not count:
            errors.append(f'{path}: no recorded WFI ASDF references')
    report.update(exposures=len(scan['files']), references=uses)
    if not scan['files']:
        errors.append('No ASDF exposures in --data')
    if not uses:
        return
    base, catalog = None, {}
    try:
        base, catalog = _catalog()
    except Exception as exc:
        errors.append(f'CRDS metadata unavailable: {exc}')
    for name in sorted(uses):
        size = digest = None
        if base:
            try:
                meta = catalog[name]
                size, digest = int(meta['size']), meta['sha1sum']
                if size <= 0 or not re.fullmatch('[0-9a-f]{40}', digest):
                    raise ValueError('invalid size or SHA-1')
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f'{name}: missing or invalid CRDS metadata: {exc}')
                size = digest = None
        for file in (root / 'wfi' / name, root / name):
            if not file.is_file() or not file.stat().st_size:
                continue
            valid = None
            if digest:
                with file.open('rb') as stream:
                    valid = file.stat().st_size == size and hashlib.file_digest(stream, 'sha1').hexdigest() == digest
            report['cache'].append(dict(path=str(file), bytes=file.stat().st_size, verified=valid))
            if valid is not False:
                break
        else:
            report['downloads'].append(dict(name=name, url=base + name if base else None, bytes=size, sha1=digest))


def _download(item, stream, target):
    digest = hashlib.sha1()
    total = 0
    with _http(item['url'], 'GET') as response:
        length = _length(response)
        expected = item['bytes'] or length
        if length and length != expected:
            raise RuntimeError('Content-Length changed')
        while block := response.read(MIB):
            total += len(block)
            if total > (expected or 2048 * MIB) or shutil.disk_usage(target).free < RESERVE + len(block):
                raise RuntimeError('Transfer exceeds size or disk budget')
            digest.update(block)
            stream.write(block)
    if not total or (expected and total != expected) or (item.get('sha1') and digest.hexdigest() != item['sha1']):
        raise RuntimeError('Transfer size or checksum mismatch')
    item['received_bytes'] = total
    stream.seek(0)


def _extract(stream, dest, item):
    # Never restore ownership, permissions, devices, symlinks or hardlinks from the tar.
    total = 0
    with gzip.GzipFile(fileobj=stream) as gz, tarfile.open(fileobj=gz, mode='r:') as archive:
        for index, member in enumerate(archive):
            path = PurePosixPath(member.name)
            if member.isdir() and not path.parts:
                continue
            if (not path.parts or path.parts[0] != item['name'] or '..' in path.parts or '\\' in member.name
                    or not (member.isdir() or member.isfile()) or member.sparse is not None or member.size < 0):
                raise ValueError('Unsafe or unexpected tar member: ' + member.name)
            total += member.size
            if index >= 100000 or total > 12 * 1024 * MIB or member.size + RESERVE > shutil.disk_usage(dest).free:
                raise RuntimeError('Archive exceeds extraction budget')
            file = dest.joinpath(*path.parts)
            if member.isdir():
                file.mkdir(parents=True, exist_ok=True)
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, file.open('xb') as output:
                    shutil.copyfileobj(src, output, MIB)
        # Read through the gzip trailer, including padding, to check CRC.
        if len(gz.read(MIB + 1)) > MIB:
            raise ValueError('Excessive trailing archive data')
    root = dest / item['name']
    with (root / item['marker']).open() as marker:
        version = marker.readline(128).strip()
    key = item['variable']
    if key == 'STPSF_PATH':
        valid = re.match(r'\d+\.\d+', version) and all(any(p.is_file() and p.stat().st_size
                for p in (root / 'WFI' / sub).rglob('*')) for sub in ('filters', 'pupils'))
    elif key == 'pandeia_refdata':
        with (root / 'roman/wfi/config.json').open() as config:
            params = json.load(config)
        valid = version == '2026.1' and isinstance(params, dict) and bool(params)
    else:
        valid = version == '2026.1' and any(p.is_file() and p.stat().st_size
                for p in (root / 'roman/wfi/psfs').rglob('*.fits*'))
    if not valid:
        raise ValueError('Invalid WFI reference structure or version: ' + item['name'])
    item.update(version=version, extracted_bytes=total)


def _apply(target, report):
    target.mkdir(mode=0o700)
    env = {}
    try:
        for item in report['downloads']:
            if report['kind'] == 'crds':
                directory = target / 'references/roman/wfi'
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / item['name']).open('xb+') as stream:
                    _download(item, stream, target)
                    if stream.read(5) != b'#ASDF':
                        raise ValueError('Missing ASDF signature')
                env['CRDS_REFPATH'] = str(target / 'references')
            else:
                with tempfile.TemporaryFile(dir=target) as stream:
                    _download(item, stream, target)
                    _extract(stream, target, item)
                env[item['variable']] = str(target / item['name'])
    except Exception as exc:
        shutil.rmtree(target)
        raise RuntimeError(f"{item['name']}: {exc}") from exc
    report.update(status='installed', environment=env,
                  usage=[f'export {key}={shlex.quote(value)}' for key, value in env.items()])
    if report['kind'] == 'crds':
        report['warning'] = 'CRDS_REFPATH replaces rather than merges roots. Do not switch from the existing cache for mixed hits.'


def manage(kind, data=None, out=None, apply=False):
    """Preview via HEAD, one-byte fallback or CRDS metadata. Apply requires fresh output."""
    if kind not in ('stpsf', 'pandeia', 'crds') or not isinstance(apply, bool):
        raise ValueError('Expected stpsf, pandeia or crds and a boolean apply')
    if apply and out is None:
        raise ValueError('--apply requires a new --out')
    if kind == 'crds':
        if data is None:
            raise ValueError('CRDS requires --data ASDF_FILE_OR_DIRECTORY')
        data = Path(data).expanduser()
        if data.is_symlink() or not (data.is_dir() or (data.is_file() and data.suffix.lower() == '.asdf')):
            raise ValueError('Invalid --data ASDF file or directory')
    elif data is not None:
        raise ValueError('--data only applies to crds')
    try:
        target = _destination(out, data) if out is not None else None
        report = dict(kind=kind, status='preview', target=str(target) if target else None,
                      target_requirement='--apply requires an explicit new --out under an existing parent',
                      cache=[], downloads=[], errors=[], apply=apply)
        if kind == 'crds':
            _crds_plan(data, report)
        else:
            _package_plan(kind, report)
        sizes = [item['bytes'] for item in report['downloads']]
        volume = target.parent if target else Path.cwd()
        free = shutil.disk_usage(volume).free
        known = sum(n for n in sizes if n is not None)
        report.update(cache_bytes=sum(row['bytes'] for row in report['cache']), free_bytes=free,
                      free_at=str(volume), download_bytes=None if None in sizes else known,
                      download_size_unknown=None in sizes, known_bytes=known)
        if sizes and known + RESERVE > free:
            report['errors'].append('Insufficient free disk space')
        if report['errors']:
            report['status'] = 'blocked'
            if apply:
                raise RuntimeError('; '.join(report['errors']))
        elif apply and sizes:
            _apply(target, report)
        elif apply:
            report['status'] = 'already_cached'
        return report
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f'{kind}: {exc}') from exc
