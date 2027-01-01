"""Read-only Roman diagnostics. Only online_context contacts a service."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib import request


SERVER = 'https://roman-crds.stsci.edu'
PMAP = re.compile(r'roman_[0-9]{4}\.pmap')


def _paths():
    # crds.core.config._std_cache_path, without importing CRDS or writing mode tags.
    env = os.environ
    root = Path(env.get('CRDS_PATH_SINGLE', env.get('CRDS_PATH',
                env.get('CRDS_DEFAULT_CACHE', '/grp/crds/cache'))))
    paths = {'path': root}
    for key, directory in [('MAP', 'mappings'), ('CFG', 'config'),
                           ('REF', 'references'), ('PICKLE', 'pickles')]:
        var = 'CRDS_' + key + 'PATH'
        path = root / directory
        if var in env:
            path = Path(env[var]) / 'roman'
        elif 'CRDS_PATH_SINGLE' not in env:
            path /= 'roman'
        paths[directory] = Path(env.get(var + '_SINGLE', path))
    return paths


def _leaves(node):
    # Only selector values are dependencies. Never evaluate a mapping or follow
    # derived_from, date keys, or the header's own name.
    if isinstance(node, ast.Dict):
        children = node.values
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        children = node.args
    elif isinstance(node, (ast.Tuple, ast.List)):
        children = node.elts
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value not in ('N/A', 'OMIT'):
            yield node.value
        return
    else:
        raise ValueError('unsupported selector')
    for child in children:
        yield from _leaves(child)


def _dependencies(paths, context, mode):
    pending, seen, refs, missing, errors = [context], set(), set(), [], []
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        file = paths['mappings'] / name
        if not file.is_file():
            missing.append(name)
            continue
        try:
            tree = ast.parse(file.read_text(encoding='utf8'))
            selector, = [n.value for n in tree.body if isinstance(n, ast.Assign)
                         and getattr(n.targets[0], 'id', None) == 'selector']
            suffix = {'.pmap': '.imap', '.imap': '.rmap', '.rmap': None}[file.suffix]
            for value in _leaves(selector):
                if not re.fullmatch(r'[\w.-]+\.[\w-]+', value):
                    raise ValueError('invalid selector filename')
                if suffix:
                    if not value.endswith(suffix):
                        raise ValueError('expected ' + suffix)
                    pending.append(value)
                else:
                    refs.add(value)
        except Exception as exc:
            errors.append(f'{name}: {exc}')
    absent = []
    for ref in sorted(refs):
        directory = paths['references']
        if mode == 'instrument':
            instrument = ref.split('_')[1] if ref.startswith('roman_') else 'wfi'
            if not re.fullmatch(r'[a-zA-Z0-9]+', instrument):
                errors.append('unknown instrument: ' + ref)
                continue
            directory /= instrument.lower()
        file = directory / ref
        try:
            if not file.is_file() or not file.stat().st_size:
                absent.append(ref)
        except OSError as exc:
            errors.append(str(exc))
    return dict(context=context, mappings=sorted(seen), missing_mappings=sorted(missing),
                reference_count=len(refs), missing_references=absent, errors=errors)


def _walk(path, errors):
    for parent, _, files in os.walk(path, onerror=lambda e: errors.append(str(e))):
        for name in sorted(files):
            file = Path(parent) / name
            if not file.is_symlink() and file.is_file():
                yield file


def local_crds(deep=False):
    """Report offline inference, not server currency or bestrefs for an exposure."""
    paths = _paths()
    errors, info = [], {}
    config = paths['config'] / 'server_config'
    if config.is_file():
        try:
            text = config.read_text(encoding='utf8')
            try:
                data = json.loads(text)
            except ValueError:
                data = ast.literal_eval(text)
            if not isinstance(data, dict):
                raise ValueError('not a dictionary')
            info = data
        except Exception as exc:
            errors.append(f'{config}: {exc}')
    explicit = os.getenv('CRDS_CONTEXT') or None
    cached = info.get('latest_context', info.get('operational_context'))
    if cached is not None and not PMAP.fullmatch(str(cached)):
        errors.append('invalid cached Roman context')
        cached = None
    effective = explicit
    if explicit == 'roman-operational':
        effective = info.get('operational_context')
    elif explicit in (None, 'latest', 'roman-latest'):
        effective = cached
    elif explicit in ('roman-edit', 'roman-versions'):
        effective = info.get(explicit[6:] + '_context')
    if not PMAP.fullmatch(str(effective)):
        effective = None
    pmaps = sorted(p.name for p in paths['mappings'].glob('roman_*.pmap')
                   if PMAP.fullmatch(p.name) and p.is_file())
    report = {k: str(v) for k, v in paths.items()}
    report.update(explicit_context=explicit, cached_context=cached, effective_context=effective,
                  cached_operational=info.get('operational_context'),
                  pmaps=pmaps, context_present=effective in pmaps if effective else None,
                  errors=errors, deep=None)
    if not deep:
        return report
    tag = paths['config'] / 'ref_cache_subdir_mode'
    try:
        mode = tag.read_text().strip() if tag.is_file() else (
            'flat' if len(list(paths['references'].glob('[!.]*'))) > 20 else 'instrument')
    except OSError as exc:
        errors.append(str(exc))
        mode = None
    if mode not in ('instrument', 'flat'):
        errors.append('unsupported reference layout: ' + str(mode))
    contexts = sorted(set(pmaps + ([effective] if effective else [])))
    checks = [_dependencies(paths, c, mode) for c in contexts] if mode in ('instrument', 'flat') else []
    size, partials, free = 0, [], None
    roots = set(paths.values()) - {paths['path']}
    for root in sorted(roots):
        if not root.is_dir() or any(p in roots for p in root.parents):
            continue
        for file in _walk(root, errors):
            try:
                size += file.stat().st_size
            except OSError as exc:
                errors.append(str(exc))
            if re.search(r'\.(part|partial|tmp|download|incomplete|crdownload)([._-]|$)', file.name, re.I):
                partials.append(str(file))
    try:
        volume = paths['path'].absolute()
        while not volume.exists() and volume != volume.parent:
            volume = volume.parent
        free = shutil.disk_usage(volume).free
    except OSError as exc:
        errors.append(str(exc))
    report['deep'] = dict(contexts=checks, reference_layout=mode, cache_bytes=size,
                          free_bytes=free, partial_files=sorted(partials))
    return report


def _plain(value):
    from collections.abc import Mapping
    if isinstance(value, Mapping):
        if 'base_format' in value and 'value' in value:
            return _plain(value['value'])
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _metadata(file):
    import asdf
    with file.open('rb') as stream, asdf.open(stream, mode='r', lazy_load=True,
                                             _force_raw_types=True) as af:
        meta = af['roman']['meta']
        inst = meta.get('instrument') or {}
        refs = meta.get('ref_file') or {}
        crds = refs.get('crds') or {}
        start = (meta.get('exposure') or {}).get('start_time')
        return _plain(dict(version=meta.get('calibration_software_version'),
                    crds_version=crds.get('version'), context=crds.get('context'),
                    references={k: v for k, v in refs.items() if k != 'crds'},
                    date=start or (meta.get('observation') or {}).get('date'),
                    file_date=meta.get('file_date') or meta.get('date'),
                    sca=inst.get('detector'), filter=inst.get('optical_element', inst.get('filter')),
                    steps=dict(meta.get('cal_step') or {})))


def _scan(path):
    errors, rows, groups = [], [], {}
    if path.is_symlink() or not path.exists():
        errors.append('Missing path or symbolic link: ' + str(path))
        files = []
    else:
        files = [path] if path.is_file() else sorted(_walk(path, errors))
    for file in files:
        if file.suffix.lower() != '.asdf' or file.name.startswith('._'):
            continue
        row = dict(path=str(file), error=None)
        rows.append(row)
        try:
            row.update(_metadata(file))
            key = (row['version'], row['context'])
            groups.setdefault(key, []).append(str(file))
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
    return dict(files=rows, errors=errors, groups=[dict(version=v, context=c, count=len(f), files=f)
                for (v, c), f in groups.items()])


def _smoke():
    result = {}

    def check(key, run):
        try:
            result[key] = dict(status='pass', detail=run())
        except (ModuleNotFoundError, FileNotFoundError) as exc:
            result[key] = dict(status='missing', detail=str(exc))
        except Exception as exc:
            result[key] = dict(status='failed', detail=f'{type(exc).__name__}: {exc}')

    def roundtrip():
        import asdf
        data = io.BytesIO()
        with asdf.AsdfFile({'probe': 1}) as af:
            af.write_to(data)
        data.seek(0)
        with asdf.open(data) as af:
            if af['probe'] != 1:
                raise ValueError('ASDF round-trip mismatch')
        return 'in-memory round trip'

    def model():
        from roman_datamodels.datamodels import ImageModel
        with ImageModel.create_fake_data(shape=(8, 8)) as image:
            if image.data.shape != (8, 8):
                raise ValueError('unexpected model shape')
        return 'synthetic 8x8 ImageModel'

    def pipeline():
        from romancal.pipeline import ExposurePipeline, MosaicPipeline
        ExposurePipeline()
        MosaicPipeline()
        return 'ExposurePipeline and MosaicPipeline initialized only'

    def psf():
        root = Path(os.environ['STPSF_PATH'])
        if not (root / 'version.txt').is_file():
            raise FileNotFoundError(str(root / 'version.txt'))
        import stpsf
        return 'WFI initialized: ' + str(stpsf.roman.WFI().detector)

    def mapping():
        from crds.core import rmap
        name = local_crds()['effective_context']
        file = _paths()['mappings'] / name
        if not file.is_file():
            raise FileNotFoundError(str(file))
        obj = rmap.load_mapping(str(file.absolute()))
        return dict(context=name, mappings=len(obj.mapping_names()), references=len(obj.reference_names()))

    check('asdf', roundtrip)
    check('roman_datamodels', model)
    check('pipeline', pipeline)
    check('stpsf', psf)
    if local_crds()['effective_context']:
        check('crds', mapping)
    else:
        result['crds'] = dict(status='untested', detail='No resolvable offline Roman context')
    return result


def _offline(*args):
    # Keep process-wide socket guard and third-party configuration out of the CLI.
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ.copy()
        env.update(CRDS_MODE='local', CRDS_READONLY_CACHE='1', CRDS_INI_FILE=tmp + '/no.ini',
                   CRDS_SERVER_URL='https://crds-serverless-mode.stsci.edu', CRDS_S3_ENABLED='0',
                   MPLCONFIGDIR=tmp, XDG_CACHE_HOME=tmp, XDG_CONFIG_HOME=tmp,
                   STPSF_PATH=env.get('STPSF_PATH') or env.get('STPSF_DATA') or str(Path.home() / 'data/stpsf-data'))
        proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), *args],
                              env=env, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1500:] or 'offline worker failed')
        return json.loads(proc.stdout)


def scan_data(path):
    return _offline('scan', str(Path(path).expanduser()))


def smoke():
    return _offline('smoke')


def online_context():
    """Explicit production JSON-RPC lookup; no local fallback or context overrides."""
    body = dict(jsonrpc='1.0', method='get_default_context', params=['roman', 'latest'], id='roman-doctor')
    url = SERVER + '/json/get_default_context/roman-doctor/'
    with request.urlopen(url, json.dumps(body).encode(), timeout=15) as response:
        payload = json.load(response)
    context = payload.get('result')
    if isinstance(context, dict) and 'crds_encoded' in context:
        from crds.client.proxy import crds_decode
        context = crds_decode(context)
    if payload.get('error') or not isinstance(context, str) or not PMAP.fullmatch(context):
        raise ValueError('Invalid Roman CRDS production response')
    return context


def sync_command(context, dest):
    """Build only. Pass env directly to subprocess, never overlay it on os.environ."""
    if not isinstance(context, str) or not PMAP.fullmatch(context):
        raise ValueError('Expected roman_NNNN.pmap')
    target = Path(dest).expanduser()
    if target.is_symlink() or target.exists():
        raise ValueError('New cache path must not exist')
    target = target.resolve()
    protected = list(_paths().values()) + [Path(v) for k, v in os.environ.items()
                 if v and (k == 'CRDS_DEFAULT_CACHE' or re.fullmatch(
                     r'CRDS_(MAP|REF|CFG|PICKLE)?PATH(_SINGLE)?', k))]
    for path in protected:
        root = path.resolve()
        if root == target or root in target.parents or target in root.parents:
            raise ValueError('Destination overlaps existing CRDS configuration')
    env = {k: v for k, v in os.environ.items() if not k.startswith('CRDS_')}
    env.update(CRDS_PATH=str(target), CRDS_SERVER_URL=SERVER, CRDS_OBSERVATORY='roman',
               CRDS_INI_FILE=str(target / '.no-ini'))
    return [sys.executable, '-I', '-B', '-m', 'crds.sync', '--roman', '--contexts', context], env


if __name__ == '__main__':
    def guard(event, args):
        if event in ('socket.connect', 'socket.sendto', 'socket.getaddrinfo'):
            raise PermissionError('Offline Roman doctor')

    sys.addaudithook(guard)
    with contextlib.redirect_stdout(sys.stderr):
        output = _smoke() if sys.argv[1:] == ['smoke'] else _scan(Path(sys.argv[2]))
    print(json.dumps(output, default=str))
