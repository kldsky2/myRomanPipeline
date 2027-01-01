"""Offline Roman WFI directory overview; never query an archive or fit pixels."""
import argparse
import json
import math
import os
import re
import tempfile
from html import escape
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy.utils import iers
from roman_l2 import NAME
from roman_coord import validate


def size(n):
    for label in ('B','KiB','MiB','GiB','TiB'):
        if n<1024 or label=='TiB': return f'{n:.1f} {label}'
        n/=1024


def inspect(path,match,at):
    import roman_datamodels as rdm
    with rdm.open(str(path)) as dm:
        m=dm.meta; e=m.exposure; ins=m.instrument
        band=str(ins.optical_element).upper(); detector=str(ins.detector).upper()
        if not (str(m.product_type).strip().upper()=='L2' and ins.name=='WFI' and e.type=='WFI_IMAGE' and
                m.model_type=='ImageModel' and (detector.lower(),band.lower())==match.groups()):
            raise ValueError('L2 WFI identity mismatch')
        t=Time(e.start_time).utc
        sec=float(e.effective_exposure_time)
        if not math.isfinite(t.mjd) or not math.isfinite(sec) or sec<=0:
            raise ValueError('Invalid time or effective exposure')
        t.precision=6
        use=True
        if at:
            x,y=map(float,m.wcs.invert(*at));ny,nx=dm.data.shape
            use=(-.5<=x<nx-.5 and -.5<=y<ny-.5)
            if use:
                ra,dec=m.wcs(x,y)
                if SkyCoord(*at,unit='deg').separation(SkyCoord(ra,dec,unit='deg')).arcsec>=.1:
                    raise ValueError('WCS round trip failed')
        return dict(pid=path.name[1:6],exposure=path.name[:25].lower(),band=band,detector=detector,
                    start_utc=t.isot,mjd_utc=float(t.mjd),effective_s=sec,status='IN' if use else 'OUTSIDE',
                    engineering=str(e.get('engineering_quality','MISSING')),problem=str(e.get('data_problem','MISSING')),
                    photom=str(m.get('cal_step',{}).get('photom','MISSING')),
                    version=str(m.get('calibration_software_version','')))


def product_kind(name):
    low=name.lower()
    for ext in ('.asdf','.parquet','.fits','.fits.gz'):
        if low.endswith(ext):return low[:-len(ext)].rsplit('_',1)[-1]
    return None


def scan(root,at,kinds=None,filters=None):
    wanted={f.upper() for f in filters or []}
    rows=[]; groups=defaultdict(list)
    selected=None if kinds is None else {k.lower() for k in kinds}
    def fail(exc):raise exc
    for folder,dirs,files in os.walk(root,onerror=fail):
        dirs[:]=sorted(d for d in dirs if not d.startswith('.'))
        for name in sorted(files):
            if name.startswith('.'):continue
            kind=product_kind(name)
            if selected is not None and kind not in selected:continue
            low=name.lower()
            tag=re.search(r'(?:^|_)(f[0-9]{3})(?=_|[.])',low) if kind else None
            band=tag[1].upper() if tag else 'Unknown'
            if wanted and (kind is None or band.upper() not in wanted):continue
            path=Path(folder)/name; rel=path.relative_to(root)
            if name=='data_access.json':continue
            level=next((s.upper() for s in rel.parts[:-1] if re.fullmatch('L[1-4]',s,re.I)),'Other')
            if low.endswith('_cal.asdf'):level='L2'
            elif low.endswith('_coadd.asdf'):level='L3'
            elif low.endswith('.parquet') and level=='Other':level='L4 candidate'
            row=dict(path=str(rel),level=level,status='INVENTORY',error='',bytes=0)
            row['access']='LINK' if path.is_symlink() else 'LOCAL'
            rows.append(row)
            try:
                if path.is_symlink():
                    row.update(target=os.readlink(path),kind=kind,product_filter=band)
                    if not path.is_file() or not os.access(path,os.R_OK):
                        row.update(access='BROKEN',status='ERROR',error='Broken or unreadable link');continue
                row['bytes']=path.stat().st_size
                if low.endswith(('.lock','.state.json','.part','.partial','.tmp')):
                    row['status']='AUXILIARY'
                    continue
                if kind is None:
                    row['status']='OTHER'
                    continue
                row.update(product_filter=band,kind=kind,absolute_path=str(path.absolute()))
                if not low.endswith('_cal.asdf'):continue
                match=NAME.fullmatch(low)
                if not match:
                    row.update(status='SKIPPED',error='Not a standard WFI imaging cal name');continue
                row.update(inspect(path,match,at))
                if row['status']=='IN':groups[(row['exposure'],row['band'])].append(row)
            except Exception as exc:
                row.update(status='ERROR',error=f'{type(exc).__name__}: {exc}')
    if (root/'data_access.json').is_file():
        from roman_access import index
        for rel,entry in index(root).items():
            if Path(rel).is_absolute() or '..' in Path(rel).parts:raise ValueError('Unsafe access record')
            if os.path.lexists(root/rel) or entry['mode']!='CLOUD':continue
            if selected is not None and entry['kind'] not in selected:continue
            if wanted and entry['band'] not in wanted:continue
            from roman_cloud import cloud_ref
            ref=cloud_ref(entry['ref'])
            rows.append(dict(path=rel,absolute_path='',target=ref['s3_uri'],level='L'+ref['level'],
                             bytes=ref['size'],status='REFERENCE',kind=ref['kind'],product_filter=entry['band'],access='CLOUD',error=''))
    timeline=[]
    for key,items in groups.items():
        first=items[0]
        if any(abs(r['mjd_utc']-first['mjd_utc'])*86400>.001 or
               abs(r['effective_s']-first['effective_s'])>.001 for r in items):
            for r in items:r.update(status='CONFLICT',error='Same exposure ID with inconsistent timing')
            continue
        rec={k:first[k] for k in ('pid','band','exposure','start_utc','mjd_utc','effective_s')}
        rec.update(detectors='|'.join(sorted({r['detector'] for r in items})),files=len(items))
        timeline.append(rec)
    timeline.sort(key=lambda r:(r['mjd_utc'],r['exposure']))
    byband=defaultdict(list); bands=[]
    for r in timeline:
        prev=byband[r['band']]
        r['gap_s']=round(float((Time(r['start_utc'])-Time(prev[-1]['start_utc'])).sec),6) if prev else None
        prev.append(r)
    for band,g in sorted(byband.items()):
        seconds=[r['effective_s'] for r in g]
        bands.append(dict(filter=band,files=sum(r['files'] for r in g),exposures=len(g),
            first_utc=g[0]['start_utc'],last_utc=g[-1]['start_utc'],min_s=min(seconds),max_s=max(seconds),
            total_s=round(math.fsum(seconds),6),span_s=round(math.fsum(r['gap_s'] for r in g[1:]),6),
            detectors='|'.join(sorted({v for r in g for v in r['detectors'].split('|')})),
            pids='|'.join(sorted({r['pid'] for r in g}))))
    return rows,timeline,bands


def main():
    p=argparse.ArgumentParser(prog='roman.py summary',description=__doc__)
    p.add_argument('--local',type=Path,default=Path('data'),help='Data folder (default ./data)')
    p.add_argument('--at',nargs=2,type=float,metavar=('RA','DEC'),help='Restrict L2 timings to geometric WCS coverage')
    p.add_argument('--out',type=Path,help='Optional NEW directory for HTML, CSV and JSON')
    p.add_argument('--kind',nargs='+',type=str.lower,help='Exact product suffixes, case insensitive (e.g. cal coadd cat)')
    p.add_argument('--filters','--filter',nargs='+',type=str.upper,help='Filename filter tags, e.g. F062 F158; intersects --kind')
    p.add_argument('--verbose',action='store_true',help='Also print chronological exposures and each product with filter and full absolute path')
    a=p.parse_args();root=a.local.resolve()
    if not root.is_dir():p.error('Missing local directory: '+str(root))
    if a.out and a.out.exists():
        p.error(f'{a.out} already exists. Omit --out for terminal only, or choose a new directory.')
    if a.out and a.out.resolve().is_relative_to(root):
        p.error('Use an output folder outside the scanned data directory')
    if a.at:
        try:validate(*a.at)
        except ValueError as exc:p.error(str(exc))
    print('Scanning local data:',root,flush=True)
    with iers.conf.set_temp('auto_download',False):
        rows,timeline,bands=scan(root,a.at,a.kind,a.filters)
    counts=Counter(r['status'] for r in rows)
    products=[r for r in rows if r['status'] not in ('AUXILIARY','OTHER')]
    info=dict(root=str(root),at=a.at,files=len(products),bytes=sum(r['bytes'] for r in products),
              scanned_files=len(rows),excluded_files=len(rows)-len(products),
              levels=dict(sorted(Counter(r['level'] for r in products).items())),file_status=dict(counts),
              total_effective_s=round(math.fsum(r['effective_s'] for r in timeline),6),
              first_utc=timeline[0]['start_utc'] if timeline else None,
              last_utc=timeline[-1]['start_utc'] if timeline else None,
              exposures=len(timeline),bands=bands,status='PARTIAL' if any(counts[k] for k in ['ERROR','CONFLICT','SKIPPED']) else ('OK' if bands else 'NO_L2'))
    by_filter=defaultdict(Counter)
    for row in products:
        stats=by_filter[row.get('product_filter','Unknown')]
        stats[row['level']]+=1
        if row['status'] in ('SKIPPED','ERROR','CONFLICT'):stats['issues']+=1
    info['products_by_filter']={name:dict(stat) for name,stat in sorted(by_filter.items())}
    summary=pd.DataFrame(bands,columns='filter files exposures first_utc last_utc min_s max_s total_s span_s detectors pids'.split())
    times=pd.DataFrame(timeline,columns='pid band exposure start_utc mjd_utc effective_s detectors files gap_s'.split())
    inventory=pd.DataFrame(rows) if rows else pd.DataFrame(columns=['path','level','status','bytes','error','product_filter','kind','absolute_path'])
    scope='All local L2' if not a.at else 'Geometric L2 coverage at '+str(a.at)
    restricted=bool(a.kind or a.filters)
    if restricted and not a.at:scope='Selected local L2'
    if a.filters:
        info['selected_filters']=sorted(set(a.filters))
        scope='Filters: '+', '.join(info['selected_filters'])+' | '+scope
    if a.kind:
        info['kinds']=sorted(set(a.kind))
        scope='Kinds: '+', '.join(info['kinds'])+' | '+scope
    levels='  '.join(f'{k}: {v}' for k,v in info['levels'].items())
    title=f"{info['status']} | {len(products)} data files ({size(info['bytes'])}) | {levels}"
    info['access']=dict(Counter(r['access'] for r in products))
    info['local_file_bytes']=sum(r['bytes'] for r in products if r['access']=='LOCAL')
    if any(k!='LOCAL' for k in info['access']):
        title=title.replace('data files','products / references')
        print('Access:',info['access'],'| Local file bytes:',size(info['local_file_bytes']),'| CLOUD not probed')
    print('Roman WFI |',title)
    print('Excluded:',counts['AUXILIARY'],'transfer files,',counts['OTHER'],'other files')
    if by_filter:
        columns=['L2','L3','L4']
        if restricted:columns.extend(sorted(set(info['levels'])-set(columns)))
        label='selected products' if restricted else 'all disk products'
        print(f"Products by filter ({label}; {' / '.join(columns)})")
        blocks=[k+' '+'/'.join(str(v[c]) for c in columns)+(f" !{v['issues']}" if v['issues'] else '')
                for k,v in sorted(by_filter.items())]
        for i in range(0,len(blocks),4):print('   '.join(blocks[i:i+4]))
    elif restricted:print('No matching products.')
    print(scope,'|',len(timeline),'unique exposures |',len(bands),'filters')
    if bands:
        print('PID:',', '.join(sorted({r['pid'] for r in timeline})))
        print('UTC starts:',info['first_utc'][:23],'to',info['last_utc'][:23])
        print('Total effective exposure: %.3f s' % info['total_effective_s'])
        print('Filter Files  Exp  First UTC           Last UTC  Each(s)    Total(s)   Span(s)')
        for r in bands:
            each=f"{r['min_s']:.3f}" if r['min_s']==r['max_s'] else f"{r['min_s']:.3f}-{r['max_s']:.3f}"
            last=r['last_utc'][:19] if r['first_utc'][:10]!=r['last_utc'][:10] else r['last_utc'][11:19]
            print(f"{r['filter']:6} {r['files']:5} {r['exposures']:4}  {r['first_utc'][:19]} {last:9} {each:9} {r['total_s']:9.3f} {r['span_s']:9.3f}")
        print('Span = first to last start, not integration. Same-day end dates omitted.')
        if a.verbose:print(times.to_string(index=False))
    else:print('No eligible L2 imaging exposures. Other files are inventoried only.')
    if a.verbose:
        print('Products: kind filter level status absolute_path')
        for r in products:
            path=root/r['path']
            print(product_kind(path.name),r.get('product_filter','Unknown'),r['level'],r['status'],path if r['access']!='CLOUD' else '-',r['access'],r.get('target',''))
    print('L2: selected %d | outside %d | errors %d | conflicts %d | skipped %d' %
          (counts['IN'],counts['OUTSIDE'],counts['ERROR'],counts['CONFLICT'],counts['SKIPPED']), flush=True)
    for error,n in Counter(r['error'] for r in rows if r['error']).most_common(3):print('Issues:',n,'x',error[:100])
    for r in [r for r in rows if r['error']][:3]:print(r['path'],r['error'][:125])
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
            dest=Path(temp)
            for name,t in [('filters',summary),('exposures',times),('files',inventory)]:t.to_csv(dest/(name+'.csv'),index=False)
            (dest/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False))
            html='<meta charset="utf-8"><title>Roman local summary</title><style>body{font:15px system-ui;margin:3%}th,td{padding:6px;border-bottom:1px solid #ddd;text-align:right}tr:hover{background:#eef5fb}</style>'
            html+=f'<h2>Roman WFI | {title}</h2><p>{escape(scope)}. Times are UTC starts. Span is not integration time. Geometry is not pixel quality.</p>'
            html+=f'<p>{len(timeline)} unique exposures in {len(bands)} filters. Total effective exposure: {info["total_effective_s"]:.3f} s. Excluded files: {info["excluded_files"]}.</p>'
            html+='<a href="files.csv">All files and issues</a> | <a href="filters.csv">Filters</a> | <a href="exposures.csv">Timeline</a>'
            if by_filter:
                breakdown=pd.DataFrame.from_dict(info['products_by_filter'],orient='index').fillna(0).astype(int)
                heading='Selected products' if restricted else 'All disk products'
                html+=f'<h3>{heading} by filter</h3>'+breakdown.to_html(border=0)
            html+=f'<p>File status: {dict(counts)}</p><h3>Filters</h3>'+summary.to_html(index=False,border=0)
            html+='<h3>Exposure timeline | gaps within each filter</h3>'+times.to_html(index=False,border=0,na_rep='–')
            (dest/'index.html').write_text(html,encoding='utf8');dest.rename(a.out)
        print('Report:',a.out/'index.html')
    return int(info['status']=='PARTIAL')


if __name__=='__main__':raise SystemExit(main())