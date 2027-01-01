"""In-place updates only after the caller has confirmed the exact pins."""
import json
import os
from pathlib import Path
import sys
import tempfile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name as norm
from packaging.version import Version

import roman_doctor as doctor
import roman_doctor_install as installer


def _active():
    root = Path(sys.prefix).resolve()
    if sys.prefix != sys.base_prefix:
        active = os.getenv('VIRTUAL_ENV')
        if active and Path(active).resolve() == root and (root/'pyvenv.cfg').is_file():
            return root
    else:
        active = os.getenv('CONDA_PREFIX')
        label = os.getenv('CONDA_DEFAULT_ENV')
        if (active and Path(active).resolve() == root and label and label not in ('base', 'root')
                and (root/'conda-meta/history').is_file() and not (root/'condabin').exists()
                and not (root/'bin/conda').exists() and not os.getenv('VIRTUAL_ENV')):
            return root
    raise ValueError('请激活与当前解释器一致的 venv 或非 base conda 环境')


# Inspect the same isolated interpreter as pip, not the CLI's user site or cwd.
_INSPECT = '''
import importlib.metadata as md, json, re, sys
from pathlib import Path
rows = []
for d in md.distributions():
    if not d.name:
        continue
    name = re.sub('[-_.]+', '-', d.name.lower())
    if name in sys.argv[1:]:
        root = Path(sys.prefix).resolve()
        files = d.files or []
        if ((d.read_text('INSTALLER') or '').strip() != 'pip' or
                d.read_text('direct_url.json') is not None or not d.read_text('RECORD') or
                not files or root not in Path(d.locate_file('')).resolve().parents or
                any(root not in Path(d.locate_file(f)).resolve().parents for f in files)):
            raise ValueError(name + ': 仅允许本环境内 pip 管理的非直接来源包')
    rows.append([name, d.version, d.requires or [], d.metadata.get_all('Provides-Extra') or []])
print(json.dumps(rows))
'''


def _inventory(exe, root, wanted, before):
    if Path(before['prefix']).resolve() != root:
        raise ValueError('解释器环境不一致')
    for name, version in wanted.items():
        old = before['packages'].get(name)
        if not old or Version(version) <= Version(old):
            raise ValueError(f'{name}: 只允许升级已有包 ({old} -> {version})')
    for path in (root/'conda-meta').glob('*.json'):
        data = json.loads(path.read_text())
        if norm(data['name']) in wanted:
            raise ValueError(f'{path.name}: 请使用 conda 管理')
        for file in data.get('files', []):
            if '.dist-info/' in file and norm(file.split('.dist-info/')[0].split('/')[-1].rsplit('-', 1)[0]) in wanted:
                raise ValueError(f'{path.name}: 包文件属于 conda')
    rows = json.loads(installer.call(exe, '-c', _INSPECT, *wanted))
    installed = {name: (v, req, extras) for name, v, req, extras in rows}
    if len(rows) != len(installed) or {n: r[0] for n, r in installed.items()} != before['packages']:
        raise ValueError('包清单重复或已变化')
    return installed


def _dependencies(installed, rows):
    # Replace old outgoing edges, retain all consumers (including non-Roman ones).
    planned = installed.copy()
    changed = set()
    for row in rows:
        meta = row['metadata']
        name = norm(meta['name'])
        if sys.version.split()[0] not in SpecifierSet(meta.get('requires_python') or ''):
            raise ValueError(f'{name}: Python 版本不兼容')
        planned[name] = (meta['version'], meta.get('requires_dist') or [], meta.get('provides_extra') or [])
        changed.add(name)
    pending = [(name, '') for name in planned]
    seen = set()
    while pending:
        name, extra = pending.pop()
        if (name, extra) in seen:
            continue
        seen.add((name, extra))
        for line in planned[name][1]:
            req = Requirement(line)
            dep = norm(req.name)
            if req.marker and not req.marker.evaluate({'extra': extra}):
                continue
            if name not in changed and dep not in changed and not extra and not req.extras:
                continue  # unchanged baseline checked by pip check
            if req.url:
                raise ValueError(f'{name} 依赖直接来源的 {dep}，不自动替换')
            if dep not in planned:
                raise ValueError(f'{name} 需要 {dep}{req.specifier}，当前未安装')
            if planned[dep][0] not in req.specifier:
                raise ValueError(f'{name} {planned[name][0]} 需要 {dep}{req.specifier}，当前组合为 {dep} {planned[dep][0]}')
            for feature in req.extras:
                if norm(feature) not in {norm(x) for x in planned[dep][2]}:
                    raise ValueError(f'{dep} 缺少 extra: {feature}')
                pending.append((dep, norm(feature)))


def prepare(pins):
    """Read-only validation including the actual wheel metadata, before any write."""
    if not isinstance(pins, list) or not pins or not all(isinstance(p, str) for p in pins):
        raise ValueError('需要非空的精确版本列表')
    wanted = installer.requests(pins, doctor.PACKAGES)
    if None in wanted.values():
        raise ValueError('必须指定 包名==正式版本')
    root = _active()
    exe = Path(sys.executable)
    before = installer.snapshot(exe)
    installed = _inventory(exe, root, wanted, before)
    installer.call(exe, *installer.PIP, 'check')
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp)/'report.json'
        installer.call(exe, *installer.PIP, 'install', '--dry-run', '--report', str(report),
                       '--only-binary=:all:', '--no-deps', '--index-url', 'https://pypi.org/simple',
                       *[f'{n}=={v}' for n, v in wanted.items()])
        rows = json.loads(report.read_text())['install']
    locked = installer.validate(rows, before['packages'].keys() - wanted.keys(), wanted)
    if locked.keys() != wanted.keys():
        raise ValueError('dry-run 包集合与确认清单不一致')
    _dependencies(installed, rows)
    return root, exe, before, installed, wanted, locked


def update_current(pins):
    """Recheck the whole selection together; never retry after installation starts."""
    root, exe, before, installed, wanted, locked = prepare(pins)
    parent = Path.home()/'.local/state/myRomanPipeline/updates'
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix='update-', dir=parent))
    log = dest/'update.json'
    recovery = '停止使用该环境。对照 before.json、install.lock 核查实际版本，按原环境备份重建后执行 pip check；未自动回滚。'
    record = dict(status='incomplete', applied=False, python=str(exe), log=str(log),
                  previous={n: before['packages'][n] for n in wanted}, updates=locked, recovery=recovery)
    (dest/'before.json').write_text(json.dumps(before, indent=2))
    log.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    try:
        if _active() != root or _inventory(exe, root, wanted, before) != installed:
            raise ValueError('环境已变化，请重新确认')
        # Shared installer writes the hash lock, checks snapshot drift, runs pip check,
        # compares the entire version inventory and imports targets in a fresh process.
        after = installer.install(exe, locked, wanted, dest, before)
        (dest/'after.json').write_text(json.dumps(after, indent=2))
        record.update(status='ready', applied=True, recovery=None)
        log.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        return record
    except Exception as exc:
        raise RuntimeError(f'{exc}\n{recovery} 记录：{log}') from exc
