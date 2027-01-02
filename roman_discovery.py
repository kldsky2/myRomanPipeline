"""Route UTC selection to the existing daily adapter; keep explicit product actions separate."""
from datetime import date,timedelta
import re


def route(args):
    args=list(args)
    if not args or args == ['--verbose']:
        return 'daily',args  # Last complete UTC day; never infer a product transfer.
    opts={x.split('=',1)[0] for x in args if x.startswith('--')}
    for option in ('--save', '--date'):
        if sum(x.split('=', 1)[0] == option for x in args) > 1:
            raise ValueError('Specify ' + option + ' only once')
    if '--date' in args:
        i=args.index('--date'); values=[]
        while i+1<len(args) and not args[i+1].startswith('-') and len(values)<2:
            values.append(date.fromisoformat(args.pop(i+1)))
        if not values or values[-1]<values[0]:raise ValueError('Expected --date START [END]')
        args.pop(i)
        if i>=2 and not args[0].startswith('-') and not args[0].endswith('.json'):
            try:float(args[0]);float(args[1])
            except ValueError:raise ValueError('Expected RA DEC before --date')
            if {'--start','--end'}&opts:raise ValueError('Conflicting date filters')
            return 'archive',args+['--start',str(values[0]),'--before',str(values[-1]+timedelta(days=1))]
        if '--manifest' in opts or (args and args[0].endswith('.json')):
            if {'--start','--end'}&opts:raise ValueError('Conflicting date filters')
            return 'archive',args+['--start',str(values[0]),'--before',str(values[-1]+timedelta(days=1))]
        args[:0]=list(map(str,values))
    if (args and re.fullmatch(r'\d{4}-\d\d-\d\d',args[0])) or opts & {'--read','--history','--future','--update','--schedule'}:
        if opts & {'--download','--link','--cloud','--access','--check-origin'}:
            raise ValueError('Use --read DIR --exposure N --save selected.json first; access requires a frozen manifest')
        return 'daily',args
    return 'archive',args


def plan(folder,args):
    import json
    import roman_archive as ar
    from daily_view import rows
    from roman_coord import public_session,products
    ar.check_destination(args.save)
    info=json.loads((folder/'run.json').read_text())
    ar.require(info.get('writer')=='roman.daily.1' and info['day']==folder.name,'Expected one daily date directory')
    exps=rows(folder,'Exposures');obs=rows(folder,'Observations')
    ar.require(len(exps)==info['exposures'] and len(obs)==info['detector_rows'],'Incomplete saved report')
    keys=set()
    for choice in args.exposure:
        match=[e for i,e in enumerate(exps,1) if choice in (str(i),e['exposure']) and (not args.pid or e['pid']==args.pid)]
        ar.require(len(match)==1,'Unknown or ambiguous exposure: '+choice)
        e=match[0];keys.add(e['exposure'])
        ar.require(sum(r['exposure']==e['exposure'] for r in obs)==int(e['detectors']),'Incomplete detector list')
    m=dict(schema=1,mode='daily-products',day=info['day'],snapshot=info['checked_utc'],sources={},parents={},files=[],gaps=[])
    for r in obs:
        if r['exposure'] not in keys:continue
        key=re.sub('_(cal|uncal|cat)$','',r['dataset'])
        ar.require(re.fullmatch(r'r\d{19}_\d{4}_wfi(?:0[1-9]|1[0-8])_[a-z0-9]+',key) and
                   key==r['exposure']+'_'+r['detector'].lower()+'_'+r['band'].lower(),'Invalid saved dataset key')
        ar.require(key not in m['parents'],'Duplicate dataset')
        m['parents'][key]=dict(band=r['band'],pid=r['pid'],detector=r['detector'],region=r['region'],
                               visit=r['visit'],exposure_start_time=r['start'],indices={})
    ar.require(m['parents'],'No detector datasets selected')
    with public_session() as s:
        s.audit=[];products(s,m)
    doc=ar.freeze(m);ar.save(doc,args.save)
    options=['--manifest',str(args.save)]
    for k in ['kind','level','filters']:
        if getattr(args,k):options+=['--'+k,*getattr(args,k)]
    if args.verbose:options.append('--verbose')
    print('All returned products for selected exposures:',args.save,'| repeat filters when linking')
    if ar.main(options) or m['gaps']:raise ValueError('Check saved inventory for gaps or empty selection')
