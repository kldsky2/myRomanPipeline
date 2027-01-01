"""Local daily reports, no external JavaScript, English plot labels."""
import csv,json,html
from datetime import datetime
from collections import Counter
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy import units as u
from matplotlib.figure import Figure
from daily_sky import geometry,write_map


def table(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields.split(),extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def skyxy(c):
    g=c.galactic
    return -g.l.wrap_at(180*u.deg).radian,g.b.radian


def plots(out,day,scope,rows,exps,targets):
    palette=['#1673aa','#ce6514','#008368','#923b71','#7c66bc','#b18b13','#298f97','#4b5667']
    bands=sorted({r['band'] for r in exps});color={b:palette[i%len(palette)] for i,b in enumerate(bands)}
    fig=Figure(figsize=(10,5.6));ax=fig.add_subplot(projection='mollweide');ax.grid(alpha=.22)
    ax.set_xticks(np.radians([-120,-60,0,60,120]),['120°','60°','0°','300°','240°'])
    ax.set_xlabel('Galactic longitude');ax.set_ylabel('Galactic latitude')
    centers=[]
    from matplotlib.collections import PolyCollection
    shapes=[];colors=[]
    for r in rows:
        if r['geometry']!='FOOTPRINT':continue
        c,rad,v=geometry(r['region']);centers.append((c.ra.deg,c.dec.deg,r['band']))
        if v is None:v=c.directional_offset_by(np.linspace(0,360,30)*u.deg,rad*u.deg)
        xx,yy=skyxy(v);xx=np.r_[xx,xx[0]];yy=np.r_[yy,yy[0]]
        if np.ptp(xx)<np.pi:
            shapes.append(np.column_stack((xx,yy)));colors.append(color[r['band']])
    if shapes:ax.add_collection(PolyCollection(shapes,facecolors=colors,edgecolors=colors,alpha=.35,lw=.45,rasterized=True))
    for b in bands:
        points=[(a,d) for a,d,k in centers if k==b]
        if points:
            x,y=skyxy(SkyCoord(*np.asarray(points).T,unit='deg'))
            ax.scatter(x,y,s=13,c=color[b],alpha=.8,label=b,rasterized=True)
    for name,ra,dec in [('GC',266.405,-28.936),('LMC',80.9,-69.76),('SMC',13.2,-72.8),('M31',10.68,41.27)]:
        x,y=skyxy(SkyCoord(ra,dec,unit='deg'));ax.plot(x,y,'+',color='#363c42');ax.annotate(name,(x,y),(4,4),textcoords='offset points',fontsize=8)
    if targets[0]:ax.scatter(*skyxy(targets[1]),marker='o',s=45,facecolors='none',edgecolors='#d73027',label='Targets')
    if centers or targets[0]:ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=6,fontsize=8)
    ax.set_title(f'Roman WFI   |   {day} UTC   |   {scope}',pad=17)
    fig.subplots_adjust(bottom=.19,top=.87)
    fig.savefig(out/'SkyMap.pdf',bbox_inches='tight');fig.savefig(out/'SkyMap.png',dpi=145,bbox_inches='tight');fig.clear()
    fig=Figure(figsize=(10,max(3,1.8+.48*len(bands))));ax=fig.add_subplot()
    starts={b:[] for b in bands}
    for r in exps:
        dt=datetime.fromisoformat(r['start'].replace('Z','+00:00'));hr=dt.hour+dt.minute/60+(dt.second+dt.microsecond/1e6)/3600
        starts[r['band']].append((hr,hr+(r['seconds'] or 0)/3600))
    for y,b in enumerate(bands):
        lo,hi=np.asarray(starts[b]).T;ys=np.full(len(lo),y)
        ax.plot(lo,ys,'|',ms=12,color=color[b]);ax.hlines(ys,lo,hi,color=color[b],lw=5)
    ax.set(xticks=range(0,25,2),xlim=(0,24),xlabel='Exposure start (UTC hour)',ylabel='Optical element',title=f'{day}   |   {scope}   |   {len(exps)} distinct exposures')
    ax.set_yticks(range(len(bands)),bands);ax.grid(axis='x',alpha=.25);ax.set_ylim(-.7,max(.7,len(bands)-.3))
    if not exps:ax.text(.5,.5,'No indexed exposures in selection',transform=ax.transAxes,ha='center')
    fig.tight_layout();fig.savefig(out/'Timeline.pdf');fig.savefig(out/'Timeline.png',dpi=145);fig.clear()


def page(out,title,note,rows,fields,images=False):
    esc=lambda v:html.escape(str(v if v is not None else ''))
    links=' &nbsp; '.join(f'<a href="{f.name}">{esc(f.name)}</a>' for f in sorted(out.iterdir()) if f.suffix in ('.csv','.json','.pdf','.ecsv','.fits'))
    body=''.join('<tr>'+''.join('<td>'+esc(r.get(k))+'</td>' for k in fields)+'</tr>' for r in rows)
    pics='<img src="SkyMap.png"><img src="Timeline.png">' if images else ''
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>'+esc(title)+'</title><style>body{max-width:1100px;margin:3em auto;font:16px/1.6 system-ui;color:#193047}a{color:#156393}img{width:100%}td,th{border-bottom:1px solid #ddd;text-align:left;padding:6px}th{position:sticky;top:0;background:#eef5fa}table{font-size:14px;width:100%}</style><h1>'+esc(title)+'</h1><p>'+esc(note)+'</p>'+links+pics+'<table><thead><tr>'+''.join('<th>'+esc(k)+'</th>' for k in fields)+'</tr></thead><tbody>'+body+'</tbody></table>',encoding='utf8')


def render(out,info,rows,exps,hits,counts,targets):
    from collections import defaultdict
    observations=defaultdict(list)
    for r in exps: observations[r['pid'],r['band']].append(r)
    stats=[]
    for (pid,b),group in sorted(observations.items()):
        durations=[r['seconds'] for r in group if r['seconds'] is not None]
        stats.append(dict(pid=pid,band=b,program=group[0]['program'],pi=group[0]['pi'],
            first=group[0]['start'],last=group[-1]['start'],exposures=len(group),
            visits=len({r['visit'] for r in group}),known_seconds=sum(durations) if durations else None,
            missing_seconds=len(group)-len(durations)))
    table(out/'Programs.csv',stats,'pid band visits exposures known_seconds missing_seconds first last program pi')
    table(out/'Observations.csv',rows,'start end pid program pi target category visit exposure detector band seconds ra dec mode levels access filedate version geometry region dataset')
    table(out/'Exposures.csv',exps,'start end pid visit exposure band seconds detectors target program pi mode category')
    table(out/'Matches.csv',hits,'name ra dec exposure start band detector pid match')
    keys='dataset exposure detector ra dec region geometry'.split()
    Table({k:np.array([np.nan if r[k] is None else float(r[k]) for r in rows],dtype=float) if k in ('ra','dec') else np.array([str(r[k] or '') for r in rows],dtype=str) for k in keys}).write(out/'Footprints.ecsv',format='ascii.ecsv')
    write_map(out/'Coverage.fits',counts)
    table(out/'Summary.csv',[info],'day source scope programs visits exposures detector_rows known_seconds missing_seconds unique_deg2 repeat_deg2 missing_geometry matches minimum_gap_s')
    (out/'run.json').write_text(json.dumps(info,indent=2,ensure_ascii=False))
    plots(out,info['day'],info['scope'],rows,exps,targets)
    note=(f"{info['scope']} · {len(exps)} 次曝光 · {len(rows)} 条探测器记录 · {len(hits)} 条几何匹配。"
          f"缺少时长 {info['missing_seconds']} 次，缺失或不支持的足迹 {info['missing_geometry']} 条。"
          '按曝光起始 UTC 分日。面积为球面网格估计；未检查坏像素。清单或筛选结果不代表全天全部观测。')
    page(out,'Roman WFI · '+info['day'],note,exps,['start','pid','band','detectors','seconds','target','program','exposure'],True)
