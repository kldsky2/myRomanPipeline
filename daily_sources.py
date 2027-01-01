"""Roman daily metadata adapters. No product requests or signed links."""
from datetime import date, datetime, timedelta, timezone
import csv, io, json, re
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import roman_coord as coord
from roman_programs import _WFI, _CAOM
from roman_archive import load

UTC = timezone.utc
DAY = timedelta(days=1)
EPOCH = date(1858, 11, 17)


def stamp(value):
    if value is None or value == '':
        return ''
    if isinstance(value, (float, int)):
        dt = datetime(1858, 11, 17, tzinfo=UTC) + timedelta(days=value)
    else:
        dt = datetime.fromisoformat(str(value).strip().replace('Z', '+00:00'))
    return dt.replace(tzinfo=dt.tzinfo or UTC).astimezone(UTC).isoformat().replace('+00:00','Z')


def frozen(path):
    m = load(json.loads(Path(path).read_text()))
    for key, parent in m['parents'].items():
        indices = parent.get('indices', {})
        ca, wf = indices.get('CAOM', {}), indices.get('WFI', {})
        yield dict({'fileSetName':key,'band':parent.get('band')}, **{**ca, **wf})


class InvalidPage(ValueError):
    """Only locally constructed messages, never raw server text."""


def detail(exc):
    if isinstance(exc, InvalidPage):return str(exc)
    if isinstance(exc, coord.Invalid) and re.fullmatch(r'HTTP [0-9]{3} or non-JSON response',str(exc)):
        return str(exc)
    return type(exc).__name__


def pages(session, day, source, *, minimal=False):
    """Stable WFI page seam or CAOM page/total checks. Discard partial results."""
    out, seen, total, page = [], set(), None, 1
    selected=[]
    overlap=0
    while True:
        if source == 'WFI':
            offset = len(out)-overlap
            q = dict(conditions=[{'exposure_start_time':f'{day}..{day+DAY}'},
                                {'dataset_category':'detector'}],
                     offset=offset, limit=1000, skip_count=False, sort_by=['fileSetName'],
                     sort_desc=[False], select_cols=_WFI + ['filedate'])
            if minimal:
                q['limit']=5000
                q['conditions']=[{'exposure_start_time':f'{day}T00:00:00..{day+DAY}T00:00:00'}]
                q['select_cols']='fileSetName exposure_start_time exposure_end_time exposure_time dataset_category detector optical_element s_region exposure_type visit_id program_category productLevel access'.split()
            context=f'WFI page={page} offset={offset}'
            j = coord.get(session, coord.SEARCH, json=q)
            if not isinstance(j,dict):raise InvalidPage(context+' response is not an object')
            if j.get('messages'):
                text=str(j['messages']).lower()
                fields=[k for k in _WFI+['filedate','conditions'] if re.search(r'\b'+re.escape(k.lower())+r'\b',text)]
                raise InvalidPage(context+' messages present; referenced fields='+','.join(fields))
            if not isinstance(j.get('search_params'),dict) or not isinstance(j.get('results'),list):
                raise InvalidPage(context+' missing search_params or results')
            p, rows, n, key = j['search_params'], j['results'], j.get('totalResults'), 'fileSetName'
            issues=[]
            if p.get('target'):issues.append('unexpected target')
            if p.get('offset')!=offset:issues.append('offset mismatch')
            # The query echo is not a canonical schema. A complete single page
            # needs no ordering; across pages check the actual returned keys.
            if len(rows)>q['limit']:issues.append('oversized page')
            if page==1 and p.get('sort_by')!=[key]:
                import sys
                echo=p.get('sort_by')
                shape=type(echo).__name__ + (f'[{len(echo)}]' if isinstance(echo,list) else '')
                mode='single page' if len(rows)==n else 'checking key order and seams'
                print(f'WFI sort_by echo={shape}; rows={len(rows)}; {mode}',file=sys.stderr)
            if issues:raise InvalidPage(context+' '+', '.join(issues))
            width=len(rows)
            if overlap:
                if not rows or rows[0] != out[-1]:
                    raise InvalidPage(context+' page seam changed')
                rows = rows[1:]
            overlap=int(width>1)
        else:
            lo = (day-EPOCH).days
            filters = [dict(paramName='obs_collection',values=['ROMAN']),
                       dict(paramName='t_min',values=[dict(min=lo,max=lo+1)])]
            q = dict(service='Mast.Caom.Filtered', format='json', page=page, pagesize=1000,
                     params=dict(columns=','.join(_CAOM), filters=filters))
            j = coord.get(session, coord.CAOM, params={'request':json.dumps(q,separators=(',',':'))})
            p, rows, key = j['paging'], j['data'], 'obsid'
            n = p['rowsFiltered']
            if (j['status']!='COMPLETE' or j.get('msg') or p['rows']!=len(rows) or
                    (n and (p['page']!=page or p['pagesFiltered']!=(n+p['pageSize']-1)//p['pageSize']))):
                raise ValueError('CAOM pagination mismatch')
        if type(n)!=int or n<0 or total not in (None,n) or not isinstance(rows,list):
            raise InvalidPage(f'{source} page={page} missing or changed total')
        total=n
        for row in rows:
            if not isinstance(row,dict) or not row.get(key) or row[key] in seen:
                raise InvalidPage(f'{source} page={page} duplicate or absent {key}')
            if source=='WFI':
                if not isinstance(row[key],str):raise InvalidPage(context+' non-string fileSetName')
                if (page>1 or n>len(rows)) and out and row[key].casefold()<=out[-1][key].casefold():
                    raise InvalidPage(context+' non-increasing fileSetName order across paged results')
            seen.add(row[key])
            field='exposure_start_time' if source=='WFI' else 't_min'
            try:t=stamp(row.get(field))
            except (ValueError,TypeError,OverflowError):
                raise InvalidPage(f'{source} page={page} row={len(out)+1} invalid {field}') from None
            if t and not (day<=date.fromisoformat(t[:10])<=day+DAY):
                raise InvalidPage(f'{source} page={page} {field} outside requested dates')
            out.append(row)
            # Inclusive server boundary belongs to the next UTC day.
            if not t or t[:10]==str(day):selected.append(row)
        if len(out)==total:
            return selected
        if not rows or len(out)>total:
            raise InvalidPage(f'{source} page={page} truncated or excessive rows')
        page += 1


def query(day, index="auto"):
    errors={}
    with coord.public_session() as s:
        s.audit=[]
        for method in (('WFI','CAOM') if index=='auto' else [index.upper()]):
            try:
                return pages(s,day,method),method,errors
            except Exception as exc:
                reason=detail(exc)
                if method=='WFI' and (isinstance(exc,InvalidPage) or reason.startswith(('HTTP 400 ','HTTP 422 '))):
                    errors['WFI_full']=reason
                    try:
                        return pages(s,day,method,minimal=True),method,errors
                    except Exception as retry_exc:
                        reason=detail(retry_exc)
                errors[method]=reason
    raise RuntimeError('No archive response validated: '+json.dumps(errors))


SCHEDULE = 'https://www.stsci.edu/roman-program-info/'


def official_text(s,url):
    p=urlsplit(url)
    if p.scheme!='https' or p.netloc not in ('www.stsci.edu','stsci.edu','roman-docs.stsci.edu') or p.query.lower().find('token')>=0:
        raise ValueError('Only STScI schedule metadata accepted')
    with s.get(url,stream=True,timeout=(6,18),allow_redirects=False) as r:
        r.raise_for_status()
        if r.status_code!=200 or not any(t in r.headers.get('Content-Type','').lower() for t in ('text/','json','csv')):
            raise ValueError('Not a schedule text response')
        data=bytearray()
        for block in r.iter_content(65536):
            data.extend(block)
            if len(data)>8000000: raise ValueError('Schedule too large')
        return data.decode('utf-8-sig')


def parse_plan(text):
    from bs4 import BeautifulSoup
    if text.lstrip().startswith('<'):
        records=[]
        for table in BeautifulSoup(text,'html.parser').select('table'):
            values=[[cell.get_text(' ',strip=True) for cell in tr.select('th,td')] for tr in table.select('tr')]
            if values: records.extend(dict(zip(values[0],r)) for r in values[1:])
    elif text.lstrip().startswith(('[','{')):
        records=json.loads(text)
        if isinstance(records,dict): records=records.get('results',records.get('segments',[]))
    else:
        records=list(csv.DictReader(io.StringIO(text)))
    out=[]
    for raw in records:
        row={re.sub('[^a-z0-9]','',str(k).lower()):v for k,v in raw.items()}
        def field(*names): return next((row[k] for k in names if row.get(k) not in (None,'')),None)
        start=field('start','startutc','starttime','scheduledstart','plannedstart','estimatedstart','starttimeutc')
        pid=field('pid','program','programid','proposalid')
        if not start or not pid: continue
        out.append(dict(start=stamp(start),end=stamp(field('end','endutc','endtime','scheduledend','estimatedend','endtimeutc')),
                        pid=str(pid),target=field('target','targetname'),band=field('band','filter','opticalelement'),
                        visit=field('visit','segment','segmentid'),status=field('status') or 'PLANNED',
                        ra=field('ra'),dec=field('dec')))
    if not out: raise ValueError('No identifiable dated schedule rows; supply --schedule FILE')
    return out


def plan(source):
    if source and not source.startswith('https://'):
        return parse_plan(Path(source).read_text(encoding='utf-8-sig')),source
    from bs4 import BeautifulSoup
    with coord.public_session() as s:
        url=source or SCHEDULE
        text=official_text(s,url)
        try: return parse_plan(text),url
        except ValueError:
            if source: raise
        links=[urljoin(url,a['href']) for a in BeautifulSoup(text,'html.parser').select('a[href]')
               if re.search(r'weekly schedule|observing schedule|weekly observing|observation schedule',a.get_text(' ',strip=True),re.I)]
        for link in dict.fromkeys(links[:4]):
            try: return parse_plan(official_text(s,link)),link
            except (ValueError,OSError): continue
    raise ValueError('No verified schedule table; use --schedule FILE or official HTTPS table')
