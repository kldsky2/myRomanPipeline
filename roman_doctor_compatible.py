"""Choose compatible release sets without changing unrelated packages."""
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distributions
from itertools import combinations, product
import sys
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name as norm
from packaging.version import Version
import roman_doctor_current as current
import roman_doctor_install as installer


def groups(installed, choices):
    links={n:set() for n in choices}
    for n,rows in choices.items():
        for deps in [installed[n][1]]+[x['requires'] for x in rows]:
            for line in deps:
                other=norm(Requirement(line).name)
                if other in links:
                    links[n].add(other)
                    links[other].add(n)
    seen=set()
    for n in choices:
        if n in seen:
            continue
        pending=[n]
        part=set()
        while pending:
            m=pending.pop()
            part.add(m)
            pending.extend(links[m]-part-set(pending))
        seen.update(part)
        yield [k for k in choices if k in part]


def select(installed,choices,check=None):
    # Prefer most packages upgraded, then newest versions in request order.
    options={n:sorted([x for x in rows if Version(x['latest'])>Version(installed[n][0])],
                      key=lambda x:Version(x['latest']),reverse=True) for n,rows in choices.items()}
    chosen,why={},{}
    for part in groups(installed,options):
        done=False
        for count in range(len(part),0,-1):
            for subset in combinations(part,count):
                for combo in product(*(options[n] for n in subset)):
                    pins={n:x['latest'] for n,x in zip(subset,combo)}
                    meta=[{'metadata':dict(name=n,version=x['latest'],requires_dist=x['requires'],
                                           requires_python=x.get('requires_python'),provides_extra=x.get('provides_extra',[]))}
                          for n,x in zip(subset,combo)]
                    try:
                        current._dependencies(installed,meta)
                        if check:
                            check([f'{n}=={v}' for n,v in pins.items()])
                    except ValueError as exc:
                        for n in subset:
                            why.setdefault(n,str(exc))
                        continue
                    chosen.update(pins)
                    done=True
                    break
                if done: break
            if done: break
    return chosen,why


def upgrade(names,local,releases):
    from roman_doctor_candidates import candidates
    statuses,options,notes={},{},{}
    failures=[]
    def load(n):
        try:
            return candidates(n,local[n],releases[n]['latest'])
        except Exception as exc:
            return [],[str(exc)]
    pending=[]
    for n in names:
        old,new=local[n],releases[n].get('latest')
        if not old: statuses[n]='未安装，跳过'
        elif not new:
            statuses[n]='查询失败'
            failures.append(n)
        elif Version(new)<=Version(old):
            statuses[n]='已是最新' if Version(old)==Version(new) else '保留本地高版本'
        else: pending.append(n)
    with ThreadPoolExecutor(4) as pool:
        for n,(rows,errors) in zip(pending,pool.map(load,pending)):
            options[n]=rows
            if errors:
                failures.append(n)
                notes[n]='部分版本未核实：'+str(errors[0])[:180]
    installed={}
    for dist in distributions():
        if dist.name:
            installed.setdefault(norm(dist.name),(dist.version,dist.requires or [],dist.metadata.get_all('Provides-Extra') or []))
    def checked(pins):
        try:
            current.prepare(pins)
        except (OSError,RuntimeError) as exc:
            failures.extend(x.split('==')[0] for x in pins)
            raise ValueError('预检失败：'+str(exc)[:220]) from exc
    chosen,why=select(installed,options,checked)
    for n in pending:
        if n in chosen:
            statuses[n]='已更新 → '+chosen[n]
            if Version(chosen[n]) < Version(releases[n]['latest']):
                notes[n]=notes.get(n,'')+' 采用较低兼容版。'+why.get(n,'')
        else:
            statuses[n]='已跳过'
            notes[n]=notes.get(n,'')+' '+why.get(n,'无可用的新版正式 wheel')
    if chosen:
        pins=[f'{n}=={v}' for n,v in chosen.items()]
        print('更新：'+', '.join(pins),flush=True)
        result=current.update_current(pins)
        print('记录：',result['log'])
    print(f"{'Package':21} {'Before':14} {'PyPI':14} 状态")
    for n in names:
        print(f"{n:21} {local[n] or '-':14} {releases[n].get('latest','-'):14} {statuses[n]}")
    for n,detail in notes.items():
        print(f'{n}：{detail.strip()}')
    print(f'已更新 {len(chosen)} 项，保留原版本 {len(pending)-len(chosen)} 项（有新版）。')
    installer.call(sys.executable,*installer.PIP,'check')
    print('当前环境依赖检查通过。')
    return int(bool(failures))
