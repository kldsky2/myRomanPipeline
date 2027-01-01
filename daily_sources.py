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


def pages(session, day, source):
    """Stable WFI page seam or CAOM page/total checks. Discard partial results."""
    out, seen, total, page = [], set(), None, 1
    while True:
        if source == 'WFI':
            offset = max(0, len(out)-1)
            q = dict(conditions=[{'exposure_start_time':f'{day}..{day+DAY}'},
                                {'dataset_category':'detector'}],
                     offset=offset, limit=1000, skip_count=False, sort_by=['fileSetName'],
                     sort_desc=[False], select_cols=_WFI + ['filedate'])
            j = coord.get(session, coord.SEARCH, json=q)
            p, rows, n, key = j['search_params'], j['results'], j['totalResults'], 'fileSetName'
            if (j.get('messages') or p.get('target') or p['offset'] != offset or
                    p['sort_by'] != [key] or len(rows)>1000):
                raise ValueError('WFI query mismatch')
            if out:
                if not rows or rows[0] != out[-1]:
                    raise ValueError('WFI page seam changed')
                rows = rows[1:]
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
            raise ValueError('Unstable total')
        total=n
        for row in rows:
            if not row[key] or row[key] in seen:
                raise ValueError('Duplicate or absent page key')
            seen.add(row[key])
            t = stamp(row.get('exposure_start_time') if source=='WFI' else row.get('t_min'))
            if t and not (day<=date.fromisoformat(t[:10])<=day+DAY):
                raise ValueError('Server ignored UTC filter')
            out.append(row)
        if len(out)==total:
            return out
        if not rows or len(out)>total:
            raise ValueError('Truncated result')
        page += 1


def query(day, index="auto"):
    errors={}
    with coord.public_session() as s:
        s.audit=[]
        for method in (('WFI','CAOM') if index=='auto' else [index.upper()]):
            try:
                return pages(s,day,method),method,errors
            except Exception as exc:
                errors[method]=type(exc).__name__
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
