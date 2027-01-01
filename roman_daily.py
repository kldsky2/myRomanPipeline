"""Daily Roman WFI archive metadata, sky coverage and planned observations (UTC)."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, date
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid
from daily_sources import DAY, UTC, frozen, plan, query, stamp
from daily_sky import AREA, NSIDE, catalog, coverage
from daily_history import record, export
from daily_report import render, table, page


def dates(start=None,end=None,days=None,future=False,today=None):
    today=today or datetime.now(UTC).date()
    if days is not None and (start or days<1):raise ValueError('Use positive --days OR explicit dates')
    if start:
        a=date.fromisoformat(start); b=date.fromisoformat(end) if end else a
    elif future:
        a=today;b=a+DAY*((days or 7)-1)
    else:
        b=today-DAY;a=b-DAY*((days or 1)-1)
    if a>b:raise ValueError('End precedes start')
    if not future and b>today:raise ValueError('Future dates require --future')
    return [a+DAY*i for i in range((b-a).days+1)]


def normalize(raw):
    def get(*keys):
        return next((raw[k] for k in keys if raw.get(k) not in (None,'')),None)
    key=str(get('fileSetName','obs_id') or '').lower()
    if get('dataset_category') and str(raw['dataset_category']).lower()!='detector':return
    if '_p_' in key:return
    m=re.fullmatch(r'(r([0-9]{5})[0-9]{14}_[0-9]{4})_(wfi[0-9]{2})_([a-z0-9]+)(?:_(?:cal|uncal|cat))?',key)
    if not m: raise ValueError('unrecognized detector identifier')
    t=stamp(get('exposure_start_time','t_min','start'))
    if not t: raise ValueError('missing start')
    end=stamp(get('exposure_end_time','t_max','end'))
    sec=get('exposure_time','t_exptime','seconds')
    if sec is not None:
        sec=float(sec)
        if not math.isfinite(sec) or sec<0:sec=None
    return dict(dataset=key,exposure=m[1],pid=str(int(m[2])),detector=m[3].upper(),
                band=str(get('optical_element','band','filters') or m[4]).upper(),
                visit=get('visit_id','visit') or m[1][1:20],start=t,end=end,seconds=sec,
                program=get('program_title','obs_title'),pi=get('pi_name','investigator_name','proposal_pi'),
                target=get('target_name','target'),category=get('program_category','proposal_type'),
                ra=get('ra','s_ra'),dec=get('dec','s_dec'),region=get('s_region','region') or '',
                mode=get('exposure_type','mode','dataproduct_type'),levels=get('productLevel','levels','calib_level'),
                access=get('access','dataRights'),version=get('calibration_software_version'),filedate=get('filedate'))


def select(items,day,bands=None):
    found={};issues=Counter()
    for raw in items:
        try:r=normalize(raw)
        except (ValueError,TypeError,OverflowError) as e:
            issues[str(e) if str(e) in ('missing start','unrecognized detector identifier') else 'invalid metadata']+=1
            continue
        if not r or r['start'][:10]!=str(day) or (bands and r['band'] not in bands):continue
        key=r['exposure'],r['detector']
        if key in found:
            prev=found[key]
            if any(r[k]!=prev[k] for k in ('start','band','seconds','region')):
                raise ValueError('Inconsistent duplicate detector metadata: '+r['exposure'])
            prev['levels']=','.join(sorted(set(str(prev['levels']).split(','))|{str(r['levels'])}))
        else:found[key]=r
    return sorted(found.values(),key=lambda r:(r['start'],r['dataset'])),dict(issues)


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['exposure']].append(r)
    result=[]
    for key,g in groups.items():
        if len({r['band'] for r in g})!=1:raise ValueError('Conflicting optical elements: '+key)
        times=[datetime.fromisoformat(r['start'].replace('Z','+00:00')) for r in g]
        if (max(times)-min(times)).total_seconds()>1:raise ValueError('Conflicting start times: '+key)
        seconds=[r['seconds'] for r in g if r['seconds'] is not None]
        known=bool(seconds) and max(seconds)-min(seconds)<0.01
        result.append(dict(g[0],seconds=seconds[0] if known else None,detectors=len(g)))
    return result


@contextmanager
def destination(folder):
    folder.parent.mkdir(parents=True,exist_ok=True)
    if folder.exists() and (folder.is_symlink() or not (folder/'run.json').is_file() or
            json.loads((folder/'run.json').read_text()).get('writer')!='roman.daily.1'):
        raise ValueError('Choose a fresh daily output path')
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.daily-') as name:
        temp=Path(name)
        yield temp
        if folder.exists():
            previous=folder.parent/'.previous'
            previous.mkdir(exist_ok=True)
            old=previous/(folder.name+'-'+uuid.uuid4().hex)
            folder.rename(old)
            try:temp.rename(folder)
            except BaseException:
                old.rename(folder);raise
        else:temp.rename(folder)


def run_day(folder,db,day,items,method,errors,targets,bands,gc,now,origin):
    rows,issues=select(items,day,bands)
    if items and not rows and issues and method!='MANIFEST' and not bands:
        raise ValueError('No usable detector records; refusing to report zero: '+str(issues))
    rows,hits,grid,unknown=coverage(rows,targets,gc)
    exps=aggregate(rows)
    counts=Counter(p for ids in grid.values() for p in ids)
    stamps=[datetime.fromisoformat(x['start'].replace('Z','+00:00')) for x in exps]
    gaps=[(b-a).total_seconds() for a,b in zip(stamps,stamps[1:]) if b>a]
    scope={'MANIFEST':'MANIFEST / PARTIAL','CAOM':'CAOM / FALLBACK' if 'WFI' in errors else 'CAOM INDEX',
           'WFI':'WFI / REDUCED' if 'WFI_full' in errors else 'WFI INDEX'}[method]
    if errors:print('Index diagnostics:',json.dumps(errors),file=sys.stderr,flush=True)
    if bands or gc:scope+=' / FILTERED'
    if issues: scope+=' / GAPS'
    info=dict(writer='roman.daily.1',day=str(day),source=method,scope=scope,checked_utc=now,
              origin=origin,errors=errors,rejected=issues,raw_rows=len(items),filters=bands,gc_center_radius_deg=5 if gc else None,
              programs=len({r['pid'] for r in rows}),visits=len({r['visit'] for r in rows}),
              exposures=len(exps),detector_rows=len(rows),missing_geometry=unknown,matches=len(hits),
              bands=dict(Counter(r['band'] for r in exps)),known_seconds=sum(r['seconds'] or 0 for r in exps) if any(r['seconds'] is not None for r in exps) else None,
              missing_seconds=sum(r['seconds'] is None for r in exps),minimum_gap_s=min(gaps,default=None),
              unique_deg2=len(counts)*AREA if counts else None,repeat_deg2=sum(v>1 for v in counts.values())*AREA if counts else None,
              nside=NSIDE,area_method='HEALPix center approximation, ICRS, available footprints only',
              history=str(db),status='PARTIAL' if issues or method!='WFI' else 'INDEX_ONLY')
    with destination(folder) as tmp:
        render(tmp,info,rows,exps,hits,counts,targets)
        info['changes']=record(db,str(day),method,now,rows,grid) if not issues else {'history':'not updated: incomplete'}
        (tmp/'run.json').write_text(json.dumps(info,indent=2))
    print(day,scope,len(exps),'exposures |',len(rows),'detector rows |',len(hits),'matches |',folder,flush=True)
    return info


def future(args,days,root,now):
    records,source=plan(args.schedule)
    selected=[r for r in records if str(days[0])<=r['start'][:10]<=str(days[-1]) and
              (not args.filters or str(r['band']).upper() in args.filters)]
    selected.sort(key=lambda r:r['start'])
    folder=root/'Planned'/(str(days[0])+'_'+str(days[-1]))
    with destination(folder) as tmp:
        fields='start end pid target band visit status ra dec'
        table(tmp/'Planned.csv',selected,fields)
        info=dict(writer='roman.daily.1',scope='SCHEDULE_ONLY',source=source.split('?')[0],checked_utc=now,rows=len(selected))
        (tmp/'run.json').write_text(json.dumps(info,indent=2))
        page(tmp,'Roman · 计划观测','计划不是执行记录，不计入历史曝光。仅显示所提供排程中的记录。',selected,fields.split())
    print('SCHEDULE_ONLY',len(selected),folder)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('start',nargs='?',help='YYYY-MM-DD UTC (default yesterday)')
    p.add_argument('end',nargs='?',help='Inclusive last UTC date')
    p.add_argument('--days',type=int,help='Last N completed UTC days; future: N days from today')
    p.add_argument('--source',choices=['auto','wfi','caom'],default='auto',help='Live index; auto tries WFI then CAOM')
    p.add_argument('--filters',nargs='+',type=str.upper)
    p.add_argument('--galactic-center',action='store_true',help='Detector centers within 5 deg of Galactic origin')
    p.add_argument('--catalog',type=Path,nargs='+',help='Local CSV files: name,ra,dec (ICRS degrees)')
    p.add_argument('--manifest',type=Path,nargs='+',help='Offline checksum-verified inventories; partial fields only')
    p.add_argument('--out',type=Path,default=Path('Daily'),help='Report root (default ./Daily)')
    p.add_argument('--future',action='store_true',help='Separate plan view, not executed data')
    p.add_argument('--schedule',help='Schedule CSV/JSON/HTML file or official STScI HTTPS table')
    p.add_argument('--history',action='store_true',help='Offline cumulative coverage and target visits for this scope')
    p.add_argument('--update',action='store_true',help='Refresh rolling 14-day window for scheduling')
    p.add_argument('--read',type=Path,help='Offline: open a saved root, selection or day; optional UTC dates')
    p.add_argument('--verbose',action='store_true',help='Print individual exposures and UTC start gaps')
    p.add_argument('--pid',help='Display one program (does not narrow the archive request)')
    p.add_argument('--exposure',nargs='+',help='Show detector records by 1-based daily number or exact exposure ID')
    p.add_argument('--access-index',type=Path,help='Overlay saved data_access.json state on --read; not a live probe')
    p.add_argument('--plan',action='store_true',help='Explicit online product list for saved exposures (no file download)')
    p.add_argument('--save',type=Path)
    p.add_argument('--kind',nargs='+')
    p.add_argument('--level',nargs='+')
    args=p.parse_args(argv)
    if args.access_index and (not args.read or args.plan):p.error('--access-index requires offline --read')
    if args.plan:
        if args.days is not None:p.error('Select one saved day directory instead of --days')
        if not args.read or not args.exposure or not args.save or any((args.start,args.days,args.manifest,args.catalog,args.update,args.schedule,args.future,args.history,args.galactic_center,args.source!='auto')):
            p.error('Use --read EXACT_DAY_DIR --exposure N [N ...] --plan --save NEW.json')
        from roman_discovery import plan
        return plan(args.read.expanduser().resolve(),args)
    if args.save or args.kind or args.level:p.error('Product options require --plan and --read')
    from daily_view import explore
    if args.read is not None:
        if any((args.days is not None,args.future,args.schedule,args.history,args.update,args.manifest,args.catalog,args.galactic_center,args.filters)):
            p.error('--read accepts dates, --pid, --source, --verbose and --exposure only')
        return explore(args.read.expanduser().resolve(),args)
    if (args.history or args.future or args.schedule) and (args.pid or args.exposure or args.verbose):
        p.error('Use display options with daily reports, not history or schedules')
    if args.schedule:args.future=True
    if args.source!='auto' and (args.manifest or args.future):p.error('Use --source only with archive queries')
    if args.future and (args.history or args.manifest or args.catalog or args.galactic_center or args.update):p.error('Schedule is separate from data')
    if args.history and (args.start or args.days is not None or args.update):p.error('History reads all saved days')
    if args.update:
        if args.start or args.days is not None or args.manifest:p.error('--update only refreshes the live rolling window')
        args.days=14
    now=datetime.now(UTC);days=dates(args.start,args.end,args.days,args.future,now.date());now=stamp(now.isoformat())
    root=args.out.expanduser().absolute()
    if args.future:return future(args,days,root,now)
    targets=catalog(args.catalog)
    args.filters=sorted(set(args.filters)) if args.filters else None
    scope={'files':sorted(str(f.resolve()) for f in args.manifest or []),'bands':args.filters,'gc':args.galactic_center}
    if args.source!='auto':scope['source']=args.source
    if args.manifest:
        for f in args.manifest:
            if not f.is_file():p.error('Manifest not found: '+str(f))
    if args.manifest or args.filters or args.galactic_center or args.source!='auto':
        tag=hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest()[:12]
        root=root/(('Manifest-' if args.manifest else 'Selection-')+tag)
    db=root/'ObservationHistory'
    if args.history and not (db/'Roman_Observations.sqlite').exists():p.error('No history in this scope')
    if any((root/name).exists() for name in ['index.html','Days.csv']) and not (root/'.roman-daily').exists():p.error('Choose a dedicated --out directory')
    if not args.history:
        items=[r for f in args.manifest for r in frozen(f)] if args.manifest else None
        for day in reversed(days) if args.update else days:
            data,method,errors=(items,'MANIFEST',{}) if items is not None else query(day,args.source)
            run_day(root/str(day),db,day,data,method,errors,targets,args.filters,args.galactic_center,now,scope)
    result=export(db,targets)
    (root/'.roman-daily').touch()
    reports=sorted(root.glob('????-??-??/run.json'))
    summaries=[json.loads(f.read_text()) for f in reports]
    table(root/'Days.csv',summaries,'day scope source programs visits exposures detector_rows known_seconds missing_seconds unique_deg2 repeat_deg2 matches checked_utc')
    import html
    links=''.join('<li><a href="'+f.parent.name+'/index.html">'+f.parent.name+'</a> · '+html.escape(r['scope'])+' · '+str(r['exposures'])+' exposures</li>' for f,r in zip(reports,summaries))
    (root/'index.html').write_text('<meta charset="utf-8"><h1>Roman WFI · UTC</h1><a href="Days.csv">Daily summary</a><ul>'+links+'</ul>',encoding='utf8')
    if args.catalog:
        table(db/'TargetHistory.csv',result,'name ra dec exposures days first last')
        print('Matched historical targets:',len(result))
    print('History:',db)
    if not args.history:explore(root,args,[root/str(day) for day in days])


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,KeyError,OSError,TypeError) as e:
        sys.exit('Daily failed; not an empty observation day. '+(type(e).__name__ if isinstance(e,OSError) else str(e)))
