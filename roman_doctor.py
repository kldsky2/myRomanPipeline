"""Roman 软件管理。日常安装和更新直接写入当前环境。"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request
from importlib.metadata import version, PackageNotFoundError

PACKAGES = 'romancal roman-datamodels rad crds stcal stpipe stpsf romanisim corgidrp'.split()
EXTRA = 'numpy scipy pandas astropy photutils pyarrow matplotlib asdf gwcs galsim pandeia.engine synphot astroquery'.split()


def inventory():
    result = {}
    for pkg in PACKAGES + EXTRA:
        try:
            result[pkg] = version(pkg)
        except PackageNotFoundError:
            result[pkg] = None
    return dict(python=sys.version.split()[0], packages=result, network_tested=False,
                meaning='Package metadata only; null = not found. References and imports not tested.')


def fetch(url):
    with urllib.request.urlopen(url, timeout=12) as response:
        return json.load(response)


def release(pkg):
    from packaging.version import Version
    from packaging.utils import canonicalize_name
    repo = 'roman-corgi/corgidrp' if pkg == 'corgidrp' else 'spacetelescope/' + pkg.replace('-', '_')
    result = {'pypi': f'https://pypi.org/pypi/{pkg}/json',
              'github': f'https://api.github.com/repos/{repo}/releases/latest'}
    try:
        meta = fetch(result['pypi'])
        v = Version(meta['info']['version'])
        files = [f for f in meta['urls'] if not f.get('yanked')]
        if (canonicalize_name(meta['info']['name']) != pkg or not files or
                v.is_prerelease or v.is_devrelease or v.local):
            raise ValueError('No verified stable release')
        result.update(latest=str(v), requires=meta['info'].get('requires_dist') or [],
                      requires_python=meta['info'].get('requires_python'), uploaded=min(f['upload_time_iso_8601'] for f in files))
    except Exception as exc:
        result['pypi_error'] = type(exc).__name__
    try:
        gh = fetch(result['github'])
        result.update(tag=gh['tag_name'], published=gh['published_at'], notes=gh['html_url'])
    except Exception as exc:
        result['github_error'] = type(exc).__name__
    return result


def plan(targets, packages, releases):
    from packaging.version import Version
    pins = []
    for pkg in targets:
        old = packages[pkg]
        new = releases[pkg].get('latest')
        if not new or not old:
            raise ValueError(f'{pkg}: 未安装或无法核实正式版，不自动安装缺失包')
        if Version(new) > Version(old):
            pins.append(f'{pkg}=={new}')
    return pins


def conflicts(pins, releases):
    from importlib.metadata import distributions
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name as norm
    selected = dict(pin.split('==') for pin in pins)
    installed = {norm(d.name): d for d in distributions() if d.name}
    issues = []
    for name in selected:
        meta = releases[name]
        spec = meta.get('requires_python')
        if spec and sys.version.split()[0] not in SpecifierSet(spec):
            issues.append(f'{name} requires Python {spec}')
        for item in meta['requires']:
            req = Requirement(item)
            if req.marker and not req.marker.evaluate():
                continue
            dep = norm(req.name)
            current = selected.get(dep) or (installed[dep].version if dep in installed else None)
            if current and current in req.specifier and not req.url:
                continue
            issues.append(f'{name} requires {req}; local/planned: {current}')
            for other in PACKAGES:
                if other not in installed or other in selected or other == name:
                    continue
                for line in installed[other].requires or []:
                    bound = Requirement(line)
                    if norm(bound.name)==dep and (not bound.marker or bound.marker.evaluate()):
                        issues.append(f'{other} {installed[other].version} requires {bound}')
    for name,d in installed.items():
        if name in selected:
            continue
        for item in d.requires or []:
            if not any(n.replace('-', '_') in item.lower().replace('-', '_') for n in selected):
                continue
            req = Requirement(item)
            dep = norm(req.name)
            if dep in selected and (not req.marker or req.marker.evaluate()) and selected[dep] not in req.specifier:
                issues.append(f'{name} requires {req}')
    return sorted(set(issues))


def run(cmd, env=None, timeout=300):
    p = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f'{Path(cmd[0]).name} exit {p.returncode}: ' +
                           re.sub(r'https?://\S+', '[URL]', (p.stderr or p.stdout)[-700:]))
    return p.stdout.strip()


def apply(dest, pins, context, science):
    dest = dest.expanduser().absolute()
    dest = dest.resolve()
    protected = [Path(sys.prefix), Path(sys.base_prefix), Path(__file__).resolve().parent]
    protected += [Path(v) for k,v in science.local_crds().items() if v and k in ('path','config','mappings','references','pickles')]
    if any(root.resolve() == dest or root.resolve() in dest.parents for root in protected):
        raise ValueError('目标不能位于当前 Python 环境、代码或 CRDS 缓存内')
    if context:
        cmd, sync_env = science.sync_command(context, dest/'crds')
    dest.mkdir(mode=0o700, exist_ok=False)
    record = {'base': sys.executable, 'pins': pins, 'context': context, 'status': 'incomplete'}
    log = dest / 'update.json'
    log.write_text(json.dumps(record, indent=2))
    if pins:
        # A venv overlays the activated conda interpreter, never the reverse.
        if sys.prefix != sys.base_prefix:
            raise ValueError('请在原始 conda 环境运行，不嵌套 venv')
        folder = dest / 'venv'
        exe = str(folder / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
        env = {k:v for k,v in os.environ.items() if not k.startswith(('PIP_', 'PYTHON'))}
        env.update(PIP_CONFIG_FILE=os.devnull, PYTHONDONTWRITEBYTECODE='1')
        run([sys.executable, '-I', '-m', 'venv', '--system-site-packages', str(folder)], env)
        py = [exe, '-I', '-B']
        info = json.loads(run(py + ['-c', 'import json,sys;print(json.dumps([sys.prefix,sys.base_prefix]))'], env))
        if Path(info[0]).resolve() != folder.resolve() or info[0] == info[1]:
            raise RuntimeError('无法确认隔离环境')
        pip = py + ['-m','pip','--isolated','--disable-pip-version-check','--no-input','--no-cache-dir']
        run(pip + ['install','--only-binary=:all:', '--no-deps','--ignore-installed',
                   '--index-url','https://pypi.org/simple','--report',str(dest/'pip.json'),*pins], env)
        run(pip + ['check'], env)
        check = ('import sys,importlib,importlib.metadata as m,pathlib\n'
                 'for pin in sys.argv[1:]:\n n,v=pin.split("==")\n d=m.distribution(n)\n'
                 ' if d.version!=v or not pathlib.Path(d.locate_file("")).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve()): raise RuntimeError(pin)\n'
                 ' importlib.import_module(n.replace("-","_"))')
        run(py + ['-c',check,*pins], env)
        record['python'] = exe
    if context:
        cache = dest / 'crds'
        run(cmd, sync_env, timeout=900)
        mapped = cache / 'mappings' / 'roman' / context
        if not mapped.is_file() or not mapped.stat().st_size:
            raise RuntimeError('新缓存未找到指定 pmap')
        probe = run([sys.executable,'-B',str(Path(__file__).resolve()),'--crds','--json'],
                    dict(sync_env,CRDS_CONTEXT=context))
        report = json.loads(probe)['local_crds']
        tree = next((t for t in report['deep']['contexts'] if t['context']==context),None)
        if not tree or tree['errors'] or tree['missing_mappings'] or len(tree['mappings']) < 2:
            raise RuntimeError('隔离缓存映射树不完整')
        record['CRDS_PATH'] = str(cache)
        record['CRDS_CONTEXT'] = context
    record['status'] = 'ready'
    log.write_text(json.dumps(record, indent=2))
    return record


def parser():
    p = argparse.ArgumentParser(prog='roman.py doctor', description=__doc__, allow_abbrev=False,
        epilog='示例：doctor --update stcal 或 doctor --update context；执行时另加 --apply --out 新目录。context 只同步映射树，不下载参考数据。')
    p.add_argument('--online', action='store_true', help='联网查 PyPI、GitHub 和 Roman CRDS')
    p.add_argument('--crds', action='store_true', help='深查本地 CRDS 映射、引用与容量')
    p.add_argument('--data', type=Path, help='只读扫描本地 ASDF 文件或目录')
    p.add_argument('--test', action='store_true', help='离线导入、初始化与依赖检查')
    p.add_argument('--json', action='store_true', help='输出 JSON 至标准输出')
    p.add_argument('--update', nargs='*', choices=PACKAGES+['context'], help='联网预览；不指定包则查看全部可更新项。context 指 CRDS 映射，crds 指软件')
    p.add_argument('--install', nargs='+', metavar='PKG', help='安装缺失包，如 corgidrp==5.1.2，支持多包，不替换现有版本：'+', '.join(PACKAGES))
    p.add_argument('--install-data', choices=['stpsf','pandeia','crds'],help='参考数据预览；crds 必须另给 --data ASDF路径；实际下载须 --apply --out 新目录')
    p.add_argument('--current',action='store_true',help='仅用于 --install，明确选择当前激活环境，实际写入还须 --apply')
    p.add_argument('--apply', action='store_true', help='执行安装/更新；选 --out 新目录或仅在安装软件时选 --current')
    p.add_argument('--out', type=Path, help='隔离安装或更新所需的新目录，父目录须存在')
    return p


def software(argv):
    from packaging.version import Version
    import roman_doctor_science as science
    p = argparse.ArgumentParser(prog='roman.py doctor', allow_abbrev=False,
        description='查询只读；安装和更新直接写入当前环境，无需再次确认。',
        epilog='支持：' + '、'.join(PACKAGES) + '。例如：doctor --update romancal')
    ops = p.add_mutually_exclusive_group()
    ops.add_argument('--query', nargs='*', metavar='包名', help='比较本地与线上版本，不指定时查全部及 CRDS 映射')
    ops.add_argument('--install', nargs='+', metavar='包名', help='安装缺失包，可指定版本，如 corgidrp==5.1.2')
    ops.add_argument('--update', nargs='*', metavar='包名', help='更新到兼容版本，冲突项跳过；默认检查已安装的受管软件')
    if any(argv.count(flag)>1 for flag in ('--install','--update','--query')):
        p.error('同一操作只写一次，多个包用空格分隔')
    a=p.parse_args(argv)
    if a.install:
        from roman_doctor_install import manage
        print(f'安装到当前环境：{sys.prefix}',flush=True)
        result=manage(a.install,PACKAGES,current=True,apply=True)
        for name,v in result['already_installed'].items():
            print(f'{name} {v} 已安装，跳过')
        for name in result['request']:
            if name in result['additions']:
                print(f"已安装 {name} {result['additions'][name]['version']}")
        if result.get('log'):
            print('安装记录：',result['log'])
        return 0
    updating=a.update is not None
    online=updating or a.query is not None
    requested=a.update if updating else a.query
    names=list(dict.fromkeys(requested or PACKAGES))
    for n in names:
        if n not in PACKAGES:
            p.error(f'不支持的软件：{n}')
    local=inventory()['packages']
    print('当前环境：',sys.prefix,flush=True)
    releases={}
    context=not updating and not requested
    if online:
        with concurrent.futures.ThreadPoolExecutor(10) as pool:
            future=pool.submit(science.online_context) if context else None
            releases=dict(zip(names,pool.map(release,names)))
    failed=False
    if not updating:
        print(f"{'Package':20} {'Local':14} {'PyPI':14} {'Date UTC':12} 状态" if online else '本地软件版本')
        for name in names:
            old=local[name]
            if not online:
                print(f"{name:20} {old or '未安装'}")
                continue
            info=releases[name]
            new=info.get('latest')
            if not new:
                state='查询失败'
                failed=True
            elif not old:
                state='未安装'
            elif Version(new)>Version(old):
                issues=conflicts([f'{name}=={new}'],releases)
                state='依赖冲突' if issues else '有新版'
            else:
                state='一致' if Version(new)==Version(old) else '本地版本较高'
            print(f"{name:20} {old or '-':14} {new or '-':14} {info.get('uploaded','')[:10]:12} {state}")
        if context:
            print('本地 CRDS 映射：',science.local_crds().get('effective_context') or '未知')
            if online:
                try:
                    print('在线 CRDS 映射：',future.result())
                except Exception as exc:
                    print('在线 CRDS 映射未核实：',type(exc).__name__)
                    failed=True
        return int(failed)
    from roman_doctor_compatible import upgrade
    return upgrade(names,local,releases)


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    # Preserve old explicit maintenance/automation invocations, especially read-only JSON runs.
    advanced={'--json','--crds','--data','--test','--online','--out','--apply','--current','--install-data'}
    if not any(x.split('=',1)[0] in advanced for x in argv) and 'context' not in argv:
        return software(argv)
    p = parser()
    a = p.parse_args(argv)
    if a.current and not a.install:
        p.error('--current 仅用于 --install')
    if a.install or a.install_data:
        if (a.install and a.install_data) or a.update is not None or a.online or a.test or a.crds:
            p.error('每次只能执行一种安装，不能混用诊断或更新')
        if bool(a.data) != (a.install_data=='crds'):
            p.error('仅 --install-data crds 必须同时提供 --data')
        if (a.apply and not (a.current or a.out)) or (a.current and a.out):
            p.error('执行时须选择 --out 新目录或 --current（仅软件安装）')
        if a.install:
            from roman_doctor_install import manage
            result=manage(a.install, PACKAGES, current=a.current, out=a.out, apply=a.apply)
        else:
            from roman_doctor_refs import manage
            result=manage(a.install_data,data=a.data,out=a.out,apply=a.apply)
        if a.json:
            print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
        else:
            print('仅预览，未安装。' if not a.apply else '执行结果：')
            if a.install:
                for name,meta in result['additions'].items():
                    print(f"  + {name:24} {meta['version']}")
                result={k:v for k,v in result.items() if k!='additions'}
            if a.install_data=='crds':
                result=dict(result, references=len(result.get('references',{})), downloads=len(result['downloads']))
            print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
        return int(result.get('status')=='blocked')
    if a.apply and (not a.update or not a.out or a.data or a.test or a.crds):
        p.error('--apply 必须明确 --update 项和 --out 新目录，不能同时做深度诊断')
    if a.out and not a.apply:
        p.error('--out 仅用于 --apply，报告可用 --json 重定向')
    if a.out and os.path.lexists(a.out.expanduser()):
        p.error('拒绝复用已有目录')
    import roman_doctor_science as science
    r = inventory()
    r.update(executable=sys.executable, local_crds=science.local_crds(deep=a.crds))
    failed = False
    if a.online or a.update is not None:
        r['network_tested'] = True
        targets = list(dict.fromkeys(a.update or PACKAGES + ['context']))
        names = [n for n in targets if n != 'context']
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            r['releases'] = dict(zip(names, pool.map(release,names)))
        if 'context' in targets:
            try:
                ctx = science.online_context()
                if not re.fullmatch(r'roman_\d{4,}\.pmap',ctx):
                    raise ValueError('Invalid context')
                r['online_context'] = ctx
            except Exception as e:
                r['context_error'] = type(e).__name__
                failed = True
        if any('latest' not in x or 'tag' not in x for x in r['releases'].values()):
            failed = True
        if a.update is not None:
            selected = names if a.update else [n for n in names if r['packages'][n] and 'latest' in r['releases'][n]]
            pins = plan(selected,r['packages'],r['releases'])
            ctx = r.get('online_context')
            issues = conflicts(pins,r['releases']) if pins else []
            r['preview'] = dict(candidates=pins, blocked_by=issues, isolated_mapping_sync=ctx, applied=False)
            if a.apply and issues:
                raise ValueError('依赖冲突，未写入：' + '; '.join(issues))
            if a.apply:
                if 'context' in targets and not ctx:
                    raise ValueError('未核实官方 Context，取消操作')
                if pins or ctx:
                    r['result'] = apply(a.out,pins,ctx,science)
                    r['preview']['applied'] = True
    if a.test:
        r['smoke'] = science.smoke()
        failed |= any(v.get('status') != 'pass' for v in r['smoke'].values())
        try:
            r['dependencies'] = run([sys.executable,'-B','-m','pip','--disable-pip-version-check','check'])
        except RuntimeError as exc:
            failed = True
            r['dependencies'] = str(exc)
    if a.data:
        r['data'] = science.scan_data(a.data.expanduser())
        data = r['data']
        failed |= bool(data['errors'] or not data['files'] or any(row['error'] for row in data['files']))
    if a.json:
        print(json.dumps(r,ensure_ascii=False,indent=2,default=str))
    else:
        print(f"Python {r['python']}  {sys.executable}")
        print(f"{'Package':22} {'Local':16} {'PyPI':15} {'Date UTC':12} {'GitHub':14} Status")
        for n,v in r['packages'].items():
            x = r.get('releases',{}).get(n,{})
            label = '-' if not x else x.get('latest','UNKNOWN')
            status = 'installed' if v else ('optional' if n=='corgidrp' else 'missing')
            if x and v:
                from packaging.version import Version
                status = 'unknown' if 'latest' not in x else ('newer available' if Version(label)>Version(v) else 'current' if Version(label)==Version(v) else 'local ahead')
            print(f"{n:22} {v or '-':16} {label:15} {x.get('uploaded','')[:10]:12} {x.get('tag','?' if x else ''):14} {status}")
        for k,v in r.items():
            if k not in ('python','packages','executable','releases','meaning','network_tested'):
                if k=='local_crds' and v.get('deep'):
                    v = dict(v, deep={x:y for x,y in v['deep'].items() if x!='contexts'})
                    v['deep']['contexts'] = [{x:(len(y) if isinstance(y,list) else y) for x,y in t.items()} for t in r[k]['deep']['contexts']]
                if k=='data':
                    v = dict(groups=[{a:b for a,b in g.items() if a!='files'} for g in v['groups']],
                             errors=v['errors']+[row for row in v['files'] if row['error']], files=len(v['files']))
                print(k, json.dumps(v,ensure_ascii=False,indent=2,default=str))
        if a.update is not None and not a.apply:
            print('仅预览，未更新。执行须指定名称、--apply 和 --out 新目录。')
        if failed:
            print('部分检查失败；请用 --json 查阅详情。',file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
        sys.exit(str(e))
