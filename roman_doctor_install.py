"""Add missing Roman packages, never replace installed distributions."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def requests(items, allowed):
    names = {}
    for item in items:
        m = re.fullmatch(r'([A-Za-z0-9_-]+)(?:==([0-9][0-9A-Za-z.]*))?', item)
        if not m or canonicalize_name(m[1]) not in allowed:
            raise ValueError(f'仅允许指定的 Roman 包名或 包名==正式版本：{item}')
        name = canonicalize_name(m[1])
        if name in names:
            raise ValueError(f'重复指定 {name}')
        v = Version(m[2]) if m[2] else None
        if v and v.is_prerelease:
            raise ValueError('不安装预发布版本')
        names[name] = str(v) if v else None
    return names


def _env():
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','PIP_'))}
    env.update(PIP_CONFIG_FILE=os.devnull, PYTHONDONTWRITEBYTECODE='1')
    return env


def call(exe, *args, timeout=300):
    try:
        p = subprocess.run([str(exe),'-I','-B',*args], text=True, capture_output=True,
                           env=_env(), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('子进程超时，请检查网络和目录状态') from exc
    if p.returncode:
        msg = re.sub(r'https?://\S+', '[URL]', (p.stderr or p.stdout)[-1200:])
        raise RuntimeError(msg)
    return p.stdout.strip()


PIP = ['-m','pip','--isolated','--disable-pip-version-check','--no-input','--no-cache-dir']


def snapshot(exe):
    output = call(exe,'-c', '''import json,importlib.metadata as m,sys
print(json.dumps([sys.prefix,sys.base_prefix,[[d.name,d.version] for d in m.distributions() if d.name]]))''')
    prefix,base,rows = json.loads(output)
    versions = {}
    for name,v in rows:
        versions.setdefault(canonicalize_name(name),v)
    return dict(prefix=prefix,base=base,packages=versions)


def validate(rows, before, wanted):
    additions = {}
    for entry in rows:
        meta = entry['metadata']
        name = canonicalize_name(meta['name'])
        v = Version(meta['version'])
        if name in before or name in additions or name in ('pip','setuptools','wheel'):
            raise ValueError(f'禁止替换已装包或安装工具链：{name}')
        if v.is_prerelease or v.local or entry.get('is_yanked') or entry.get('is_direct'):
            raise ValueError(f'拒绝非正式或非索引版本：{name} {v}')
        info = entry['download_info']
        url = urlsplit(info['url'])
        digest = info['archive_info'].get('hashes',{}).get('sha256','')
        if (url.scheme!='https' or url.netloc!='files.pythonhosted.org' or
                not re.fullmatch('[a-f0-9]{64}',digest) or not url.path.endswith('.whl') or
                parse_wheel_filename(url.path.rsplit('/',1)[-1])[:2] != (name,v)):
            raise ValueError(f'非 PyPI wheel 或缺少有效散列：{name}')
        if any(Requirement(line).url for line in meta.get('requires_dist',[]) or []):
            raise ValueError('拒绝外部 URL 依赖')
        additions[name] = dict(version=str(v),sha256=digest)
    for name,v in wanted.items():
        if name not in additions or (v and Version(additions[name]['version'])!=Version(v)):
            raise ValueError(f'解析结果不含预期版本：{name}')
    return additions


def resolve(exe, before, wanted):
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp)/'report.json'
        constraints = Path(tmp)/'constraints.txt'
        lines = [f'{n}=={Version(v)}' for n,v in before.items() if re.fullmatch('[a-z0-9][a-z0-9-]*',n)]
        constraints.write_text('\n'.join(lines)+'\n')
        cmd = ['install','--dry-run','--report',str(report),'--only-binary=:all:',
               '--index-url','https://pypi.org/simple','-c',str(constraints)]
        if '--only-final' in call(exe,*PIP,'install','--help'):
            cmd += ['--only-final',':all:']
        call(exe,*PIP,*cmd,*[n+('=='+v if v else '') for n,v in wanted.items()])
        return validate(json.loads(report.read_text())['install'],before,wanted)


def install(exe, additions, wanted, root, before):
    lock = root/'install.lock'
    lock.write_text(''.join(f"{n}=={r['version']} --hash=sha256:{r['sha256']}\n" for n,r in additions.items()))
    if snapshot(exe)!=before:
        raise ValueError('环境已变化，请重新预览')
    call(exe,*PIP,'install','--require-hashes','--only-binary=:all:','--no-deps',
         '--index-url','https://pypi.org/simple','-r',str(lock),timeout=900)
    call(exe,*PIP,'check')
    after = snapshot(exe)
    expected = {**before['packages'],**{n:x['version'] for n,x in additions.items()}}
    if after['packages'] != expected:
        raise RuntimeError('安装后版本清单与锁定计划不一致')
    call(exe,'-c','import sys,importlib; [importlib.import_module(n.replace("-","_")) for n in sys.argv[1:]]',*wanted)
    return after


def manage(items, allowed, current=False, out=None, apply=False):
    names = requests(items,allowed)
    if current and out is not None or apply and not current and out is None:
        raise ValueError('执行时必须选 --current 或 --out 新目录，不能同时使用')
    exe = Path(sys.executable)
    if current and apply:
        conda = os.environ.get('CONDA_PREFIX')
        if sys.prefix==sys.base_prefix and (not conda or Path(conda).resolve()!=Path(sys.prefix).resolve() or os.getenv('CONDA_DEFAULT_ENV')=='base'):
            raise ValueError('只允许在已激活的非 base conda 或 venv 内安装')
    dest = Path(out).expanduser().absolute() if out else None
    if dest:
        if os.path.lexists(dest) or not dest.parent.is_dir():
            raise ValueError('目标须为尚不存在的目录，父目录须存在')
        protected = [Path(sys.prefix),Path(sys.base_prefix),Path(__file__).parent]
        if os.getenv('CRDS_PATH'):
            protected.append(Path(os.environ['CRDS_PATH']))
        if any(p.resolve() in dest.resolve().parents for p in protected):
            raise ValueError('禁止在代码、缓存或解释器目录中写入')
        if sys.base_prefix!=sys.prefix:
            raise ValueError('隔离安装需从原始 conda 环境运行')
    original = snapshot(exe)
    before = original['packages']
    for n,v in names.items():
        if n in before and v and Version(v)!=Version(before[n]):
            raise ValueError(f'{n} 已安装 {before[n]}，不替换；请单独检查 --update')
    wanted = {n:v for n,v in names.items() if n not in before}
    record = dict(request=names,already_installed={n:before[n] for n in names if n in before},
                  target=str(dest) if dest else sys.prefix if current else 'preview only',
                  free_bytes=shutil.disk_usage(dest.parent if dest else sys.prefix).free,
                  applied=False, additions={}, status='no-op')
    if not wanted:
        return record
    call(exe,*PIP,'check')
    additions = resolve(exe,before,wanted)
    record.update(status='preview',additions=additions)
    if not apply:
        return record
    if current:
        parent=Path.home()/'.local/state/myRomanPipeline/installs'
        parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        dest=Path(tempfile.mkdtemp(prefix='install-',dir=parent))
    else:
        dest.mkdir(mode=0o700)
    log=dest/'install.json'
    record.update(status='incomplete',log=str(log))
    log.write_text(json.dumps(record,indent=2))
    (dest/'before.json').write_text(json.dumps(original,indent=2))
    try:
        if not current:
            folder=dest/'venv'
            call(exe,'-m','venv','--system-site-packages',str(folder))
            exe=folder/'bin/python'
        active=snapshot(exe)
        if not current and (Path(active['prefix']).resolve()!=folder.resolve() or active['prefix']==active['base']):
            raise ValueError('隔离验证失败')
        if current and active!=original or set(active['packages']).intersection(additions):
            raise ValueError('环境已变化')
        after=install(exe,additions,wanted,dest,active)
        (dest/'after.json').write_text(json.dumps(after,indent=2))
        record.update(status='ready',applied=True,python=str(exe))
        log.write_text(json.dumps(record,indent=2))
        return record
    except Exception as e:
        hint='对照 before.json 和 install.lock 核查部分安装，勿自动卸载。' if current else '不要启用该目录，继续使用原解释器。'
        raise RuntimeError(f'{e}\n{hint} 记录：{log}') from e
