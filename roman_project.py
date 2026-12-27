"""Local counterpart workflow. No shell commands or remote inputs in recipes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from roman_coord import FILTERS
from roman_doctor import inventory

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def recipe(path):
    cfg = read(path)
    allowed = {'task','local','l4','cache','out','ra','dec','radius','filters','competition','photometry','target'}
    if not isinstance(cfg,dict) or set(cfg)-allowed or cfg.get('task')!='counterpart':
        raise ValueError('Expected counterpart recipe; unknown fields are not allowed')
    if 'photometry' in cfg:
        p=cfg['photometry']
        if not isinstance(p,dict) or set(p)-{'primary','secondary','prefer_existing','continue_on_secondary_failure','catalog_origin'} or p.get('primary')!='official' or p.get('secondary') not in (None,'crowdscope'):
            raise ValueError('Expected official primary and optional crowdscope secondary')
        if any(type(p.get(k,True)) is not bool for k in ('prefer_existing','continue_on_secondary_failure')):
            raise ValueError('Expected boolean policy values')
        if p.get('catalog_origin','unspecified_local') not in ('archive','local_rerun','unspecified_local'):raise ValueError('Unknown catalog origin')
        if 'cache' in cfg or 'competition' in cfg:raise ValueError('Cache and competition use the legacy workflow')
        prefer=p.get('prefer_existing',True)
        if prefer!=('l4' in cfg) or (not prefer and 'catalog_origin' in p):raise ValueError('Supply l4 only for existing catalogs')
        if (not prefer or p.get('secondary')) and 'local' not in cfg:raise ValueError('Need local L2 for fitting')
        names=[k for k in ('local','l4','out') if k in cfg];key='local'
    else:
        if ('local' in cfg)==('cache' in cfg):raise ValueError('Supply either local L2 or cache')
        key='local' if 'local' in cfg else 'cache';names=(key,'l4','out')
    base=path.resolve().parent
    for name in names:
        raw = cfg.get(name)
        if not isinstance(raw,str) or not raw.strip() or '://' in raw:
            raise ValueError('Expected local path: '+name)
        candidate = base / Path(raw).expanduser()
        if name=='out' and (candidate.exists() or candidate.is_symlink()):
            raise ValueError('Use a new output directory')
        cfg[name] = (base/Path(raw).expanduser()).resolve()
        if name!='out' and not cfg[name].is_dir():
            raise ValueError('Missing directory: '+name)
    if key=='cache':
        if set(cfg)&{'filters','ra','dec','radius'}:
            raise ValueError('Cached geometry and filters are immutable')
        data=read(cfg[key]/'summary.json')
        if data['method']!='dual' or data['mode']!='archive' or data['status'] not in ('COMPLETE','PARTIAL'):
            raise ValueError('Expected a dual archive run')
        cfg.update(ra=data['ra'],dec=data['dec'],radius=data['radius_arcsec'])
    cfg.setdefault('radius',3)
    if not all(type(cfg.get(k)) in (int,float) and math.isfinite(cfg[k]) for k in ('ra','dec','radius')) or not (
            0<=cfg['ra']<360 and -90<=cfg['dec']<=90 and .1<=cfg['radius']<=30):
        raise ValueError('Use ICRS decimal degrees; radius 0.1 to 30 arcsec')
    filters=cfg.get('filters',[])
    if not isinstance(filters,list) or not set(filters)<=FILTERS or ('filters' in cfg and not filters):
        raise ValueError('Expected a list of WFI filters')
    if 'competition' in cfg:
        ids=cfg['competition']
        if not isinstance(ids,list) or len(ids)!=2 or len(set(ids))!=2 or not all(re.fullmatch('C[0-9]+',x) for x in ids):
            raise ValueError('Expected two distinct run-local C identifiers')
    return cfg


def official_first(cfg, plan):
    from types import SimpleNamespace
    dest=cfg['out']; policy=cfg['photometry']
    prefer=policy.get('prefer_existing',True)
    secondary=policy.get('secondary')=='crowdscope'
    mode=('reference' if 'local' in cfg else 'l4') if prefer else 'official'
    common=[cfg['ra'],cfg['dec'],'--radius',cfg['radius']]
    if cfg.get('filters'):common+=['--filters',*cfg['filters']]
    if 'local' in cfg:common+=['--local',cfg['local']]
    steps={'primary':common+['--method',mode,'--out',dest/'primary']}
    if prefer:steps['primary']+=['--l4',cfg['l4']]
    if secondary:steps['secondary']=common+['--method','crowdscope','--out',dest/'secondary']
    report=dict(status='PLAN',recipe=cfg,steps=steps,completed=[],environment=inventory(),
                primary='PENDING',secondary='PENDING' if secondary else 'NOT_REQUESTED',
                meaning='Execution only. Local catalog origin is user-declared; no automatic rerun or flux correction.',
                source_sha256=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(ROOT.glob('*.py')))).hexdigest())
    if plan:
        print(json.dumps(report,default=str,indent=2));return 0
    dest.mkdir(parents=True,exist_ok=False)
    def save():
        tmp=dest/'workflow.tmp'
        tmp.write_text(json.dumps(report,indent=2,default=str,allow_nan=False))
        tmp.replace(dest/'workflow.json')
    report['status']='RUNNING'
    for stage,args in steps.items():
        report['stage']=stage;save()
        try:
            with (dest/(stage+'.log')).open('x') as log:
                code=subprocess.run([sys.executable,'-B',str(ROOT/'roman.py'),'phot',*map(str,args)],stdout=log,stderr=subprocess.STDOUT).returncode
            if code:raise ValueError('Inspect '+stage+'.log')
            folder=dest/stage; data=read(folder/'summary.json')
            if data['status'] not in ('COMPLETE','PARTIAL'):raise ValueError('Invalid branch status')
            if stage=='primary':
                entries=table(folder/('l4' if mode=='l4' else 'official')/'availability.csv')
                available=[e for e in entries if e['status'] in ('archive','rerun')]
                if not available:raise ValueError('No usable exposures')
                rows=table(folder/'photometry.csv')
                if sum(int(e['rows']) for e in available)!=len(rows):raise ValueError('Catalog count mismatch')
                contexts=sorted({e['context'] for e in available if e.get('context')})
                report.update(available=len(available),inputs=len(entries),measurements=len(rows),
                              primary_table=folder/'photometry.csv',recorded_catalog_contexts=contexts,
                              provenance=policy.get('catalog_origin','unspecified_local') if prefer else 'RomanCal rerun',advisories=[])
                if 'roman_0104.pmap' in contexts:report['advisories'].append('Check ice-flat normalization before inferring variability.')
                if any(not e.get('context') for e in available):report['advisories'].append('Verify missing reference contexts.')
                if not rows:report['advisories'].append('No catalog rows; not a flux upper limit.')
            else:
                import pandas as pd
                from phot_compare import compare
                crowd=pd.read_csv(folder/'crowdscope/photometry.csv').drop(columns=['distance_arcsec','rank_id'],errors='ignore')
                ref=pd.read_csv(report['primary_table']).drop(columns=['distance_arcsec'],errors='ignore')
                if set(crowd.file)!={e['file'] for e in entries}:raise ValueError('Exposure mismatch')
                _,pairs=compare(crowd,ref,entries,SimpleNamespace(ra=cfg['ra'],dec=cfg['dec'],match=.10,tolerance=.20))
                pairs['catalog_origin']=report['provenance']
                pairs.to_csv(dest/'comparison.csv',index=False)
                report['strict_pairs']=int(pairs.strict.sum())
                if not report['strict_pairs']:report['advisories'].append('No strict comparison pairs.')
            report[stage]=data['status'];report['completed'].append(stage)
        except Exception as exc:
            report[stage]='FAILED';report['error']=str(exc)
            report['status']='PARTIAL' if stage=='secondary' and policy.get('continue_on_secondary_failure',True) else 'FAILED'
            if stage=='primary' and secondary:report['secondary']='NOT_RUN'
            save();return 2 if report['status']=='PARTIAL' else 1
        save()
    report['status']='PARTIAL' if any(report[k]=='PARTIAL' for k in steps) else 'COMPLETE'
    save();print(report['status'],dest/'workflow.json');return 0 if report['status']=='COMPLETE' else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__,epilog='See WORKFLOW.md for local and cached examples.')
    parser.add_argument('project',type=Path)
    parser.add_argument('--plan',action='store_true',help='Check recipe paths and print a read-only plan')
    o=parser.parse_args()
    cfg=recipe(o.project)
    dest=cfg['out']
    if 'photometry' in cfg:
        if any(dest.is_relative_to(cfg[n]) for n in ('local','l4') if n in cfg):raise ValueError('Keep output outside input trees')
        return official_first(cfg,o.plan)
    root=cfg.get('cache',dest/'phot')
    steps={}
    if 'local' in cfg:
        steps['phot']=['--local',cfg['local'],'--l4',cfg['l4'],'--method','dual','--official','archive',
                       '--radius',cfg['radius'],'--out',root]
        steps['phot'][:0]=[cfg['ra'],cfg['dec']]
        if cfg.get('filters'):
            steps['phot']+=['--filters',*cfg['filters']]
    steps['match']=['--run',root,'--l4',cfg['l4'],'--out',dest/'match']
    if 'competition' in cfg:
        steps['match']+=['--competition',*cfg['competition']]
    steps['qa']=['--run',root,'--out',dest/'qa']
    report=dict(status='PLAN',recipe=cfg,steps=steps,completed=[],environment=inventory(),
                source_sha256=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(ROOT.glob('*.py')))).hexdigest(),
                meaning='Execution status, not counterpart identification. Missing matches are not upper limits.')
    if any(dest.is_relative_to(cfg[n]) for n in ('local','cache','l4') if n in cfg):
        raise ValueError('Keep output outside the input trees')
    if o.plan:
        print(json.dumps(report,default=str,indent=2));return 0
    dest.mkdir(parents=True,exist_ok=False)
    def save():
        tmp=dest/'workflow.tmp'
        tmp.write_text(json.dumps(report,indent=2,default=str,allow_nan=False))
        tmp.replace(dest/'workflow.json')
    report['status']='RUNNING'
    try:
        for stage,args in steps.items():
            report['stage']=stage
            save()
            print(stage,flush=True)
            with (dest/(stage+'.log')).open('x') as log:
                result=subprocess.run([sys.executable,'-B',str(ROOT/'roman.py'),stage,*map(str,args)],
                                      stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise ValueError('Inspect '+str(dest/(stage+'.log')))
            report['completed'].append(stage)
        report['stage']='validate'
        summary=read(root/'summary.json')
        qa=read(dest/'qa/qa.json')
        strict=table(dest/'qa/strict.csv')
        coverage=table(dest/'match/coverage.csv')
        archive=sum(r['status']=='archive' for r in coverage)
        if len(coverage)!=summary['inputs'] or len(qa['frames'])!=len(coverage) or qa['status']!=summary['status']:
            raise ValueError('Exposure or status mismatch')
        entries=table(root/'official/availability.csv')
        contexts=sorted({r.get('context') for r in entries if r.get('context')})
        report['recorded_catalog_contexts']=contexts
        report['advisories']=[]
        if 'roman_0104.pmap' in contexts:
            report['advisories'].append('Check commissioning ice-flat normalization before inferring variability. No flux adjustment was applied. https://roman-docs.stsci.edu/roman-news-hub/known-issues/known-issues-for-wfi-exposure-level-data-products')
        if not contexts or any(not r.get('context') for r in entries):
            report['advisories'].append('Some catalog contexts are unknown. Verify original products.')
        competition=table(dest/'match/competition.csv') if 'competition' in cfg else []
        report.update(phot_status=summary['status'],inputs=len(coverage),available=archive,
                      strict_pairs=len(strict),strict_sources=len({r['source_id'] for r in strict}),
                      match_statistics=table(dest/'match/statistics.csv'),science_hash=qa['science_hash'],
                      candidates=str(root/'catalog.csv'),measurements=str(root/'photometry.csv'))
        # Keep position ranking separate from evidence for an association.
        candidates=table(root/'catalog.csv')
        from collections import defaultdict
        by_id=defaultdict(list)
        for row in strict:by_id[row['source_id']].append(row['band'])
        if not set(by_id)<=set(row['source_id'] for row in candidates):
            raise ValueError('Strict source missing from catalog')
        with (dest/'candidates.csv').open('x',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['source_id','ra','dec','distance_arcsec','class_code','strict_pairs','strict_bands'])
            for row in sorted(candidates,key=lambda x:float(x['distance_arcsec'])):
                bands=by_id[row['source_id']]
                writer.writerow([row[k] for k in ('source_id','ra','dec','distance_arcsec','class_code')]+
                                [len(bands),' '.join(sorted(set(bands)))])
        report['candidate_count']=len(candidates)
        report['status']='COMPLETE' if (archive==len(coverage) and all(int(r['available'])==int(r['rows']) for r in report['match_statistics']) and summary['status']=='COMPLETE'
            and all(r['status']=='ok' for r in competition)) else 'PARTIAL'
        if not strict or not archive or not any(int(r['strict']) for r in report['match_statistics']):report['status']='HOLD'
    except Exception:
        report['status']='FAILED'
        raise
    finally:
        save()
    print(report['status'],dest/'workflow.json')
    return 0 if report['status']=='COMPLETE' else 2


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,KeyError,OSError,TypeError) as exc:sys.exit(str(exc))