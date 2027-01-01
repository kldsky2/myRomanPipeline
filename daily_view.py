"""Offline display of daily snapshots. Never pool different query scopes."""
import csv
import json
import tempfile
from pathlib import Path
from datetime import date, datetime
from collections import defaultdict


def rows(folder,name):
    with (folder/(name+'.csv')).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def show(data,fields):
    keys=fields.split()
    print(' | '.join(keys))
    for r in data:
        print(' | '.join(''.join(c if c.isprintable() else ' ' for c in str(r[k])) or '-' for k in keys))


def snapshot(folder,args):
    info=json.loads((folder/'run.json').read_text(encoding='utf8'))
    if info.get('writer')!='roman.daily.1' or info.get('day')!=folder.name:return
    if args.source!='auto' and info['source']!=args.source.upper():return
    import re
    groups=defaultdict(list)
    modes=defaultdict(set)
    if args.access_index:
        from roman_access import index
        file=args.access_index.expanduser()
        if file.name!='data_access.json' or not file.is_file():raise ValueError('Expected data_access.json')
        for item in index(file.parent).values():
            for key in item['parents']:
                modes[key.lower()].add('L'+item['level']+' '+item['kind']+' '+item['mode'])
    for r in rows(folder,'Observations'):
        key=re.sub('_(cal|uncal|cat)$','',r['dataset'].lower())
        r['saved_access']=', '.join(sorted(modes[key]))
        groups[r['exposure']].append(r)
    exps=rows(folder,'Exposures')
    if (len(exps)!=info['exposures'] or len(groups)!=len(exps) or
            sum(map(len,groups.values()))!=info['detector_rows']):
        raise ValueError('Inconsistent report counts: '+str(folder))
    previous=None
    for i,e in enumerate(exps,1):
        dt=datetime.fromisoformat(e['start'].replace('Z','+00:00'))
        records=groups.pop(e['exposure'],[])
        if len(records)!=int(e['detectors']) or not records:raise ValueError('Detector mismatch: '+str(folder))
        e.update(no=i,gap_s='' if previous is None else round((dt-previous).total_seconds(),6),chips=records)
        previous=dt
    print('\n',folder,info['scope'],info['checked_utc'])
    stats=[p for p in rows(folder,'Programs') if not args.pid or p['pid']==args.pid]
    show(stats,'pid band visits exposures known_seconds missing_seconds program pi')
    view=[e for e in exps if (not args.pid or e['pid']==args.pid) and
          (not args.exposure or any(v in (str(e['no']),e['exposure']) for v in args.exposure))]
    if args.verbose or args.exposure:show(view,'no start end gap_s pid target band seconds detectors mode visit exposure')
    if args.exposure:
        for e in view:show(e['chips'],'detector ra dec band seconds levels access version geometry dataset')
    if not view and (args.pid or args.exposure):return
    return dict(label=f"{folder.name} · {info['scope']} · {folder.parent.name}",checked=info['checked_utc'],exps=view)


def explore(root,args,folders=None):
    if folders is None:
        start=date.fromisoformat(args.start) if args.start else date.min
        end=date.fromisoformat(args.end) if args.end else start if args.start else date.max
        folders=[]
        for file in sorted(root.rglob('run.json')):
            if any(x.startswith('.') for x in file.relative_to(root).parts):continue
            try:day=date.fromisoformat(file.parent.name)
            except ValueError:continue
            if start<=day<=end:folders.append(file.parent)
    data=[s for folder in folders if (s:=snapshot(folder,args)) is not None]
    if not data:raise ValueError('No matching saved reports or exposure; no archive request in --read mode')
    template=Path(__file__).with_name('daily_view.html').read_text(encoding='utf8')
    payload=json.dumps(data,ensure_ascii=True).replace('<',r'\u003c')
    out=root/'Explorer.html'
    if out.exists():
        with out.open('rb') as fh:
            if not fh.read(80).startswith(b'<!doctype html><!-- roman.daily.view -->'):
                raise ValueError('Refusing to replace unrelated Explorer.html')
    with tempfile.NamedTemporaryFile(mode='w',dir=root,encoding='utf8',delete=False) as f:
        f.write(template.replace('/*SNAPSHOTS*/',payload))
    Path(f.name).replace(out)
    print('Explorer:',out)
