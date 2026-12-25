"""Build a self-contained offline blink atlas and candidate reports."""
import argparse
import base64
import csv
import io
import json
from pathlib import Path
import re
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from PIL import Image
if __package__:
    from .roman_cutout import cutout, position
else:
    from roman_cutout import cutout, position


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def candidates(catalog, photometry=None):
    records = rows(catalog)
    if records and all(not r.get('rank_id') and r.get('distance_arcsec') and r.get('source_id') for r in records):
        for i,row in enumerate(sorted(records,key=lambda x:(float(x['distance_arcsec']),x['source_id'])),1):
            row['rank_id']=f'S{i:04d}'
    lookup = {}
    result = []
    for i, row in enumerate(records):
        position(float(row['ra']), float(row['dec']))
        labels = []
        for key, prefix in [('rank_id', 'S'), ('source_id', 'C')]:
            label = row.get(key, '')
            if not label:
                continue
            if label in lookup or not re.fullmatch(prefix + '[0-9]+', label):
                raise ValueError('Invalid or duplicate candidate ID: ' + label)
            lookup[label] = i
            labels.append(label)
        if not labels:
            raise ValueError('Expected rank_id or source_id')
        result.append(dict(label=' / '.join(labels), info=row, measurements=[]))
    if not records:
        raise ValueError('Empty catalog')
    for row in rows(photometry) if photometry else []:
        ids = [row[k] for k in ('source_id', 'rank_id') if row.get(k)]
        found = {lookup[k] for k in ids if k in lookup}
        if not found:
            continue
        if len(found) != 1:
            raise ValueError('Conflicting measurement IDs')
        item = result[found.pop()]
        if any(item['info'].get(k) and row.get(k) and row[k] != item['info'][k]
               for k in ('source_id', 'rank_id')):
            raise ValueError('Measurement ID mismatch')
        item['measurements'].append(row)
    return result, lookup


def raster(data, bad):
    valid = np.isfinite(data) & ~bad
    img = np.zeros(data.shape, dtype=np.uint8)
    if valid.any():
        vals = data[valid].astype(float)
        lo, hi = np.percentile(vals, [.5, 99.5])
        if hi <= lo:
            hi = max(vals.max(), lo+1.)
        img[valid] = 12 + 243*np.arcsinh(8*np.clip((vals-lo)/(hi-lo), 0, 1))/np.arcsinh(8)
    stream = io.BytesIO()
    Image.fromarray(img[::-1]).save(stream, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()


def frame(data, bad, wcs, sky):
    x, y = wcs.world_to_pixel(sky)
    h, w = data.shape
    points = [[float(i+.5), float(h-.5-j)] if -.5 <= i < w-.5 and -.5 <= j < h-.5 else None
              for i, j in zip(x, y)]
    return dict(url=raster(data, bad), width=w, height=h, points=points,
                masked=int(bad.sum()))


def build(images, catalog, out, photometry=None, source=None, size=201, center=None):
    items, lookup = candidates(catalog, photometry)
    first = lookup[source] if source else 0
    sky = SkyCoord([float(r['info']['ra']) for r in items],
                   [float(r['info']['dec']) for r in items], unit='deg')
    ra, dec = center if center is not None else (sky[first].ra.deg, sky[first].dec.deg)
    frames = []
    for path in images:
        stamp = cutout(path, ra, dec, size)
        wcs = WCS(stamp['SCI'].header)
        data = stamp['SCI'].data
        bad = stamp['BADMASK'].data.astype(bool)
        native = frame(data, bad, wcs, sky)
        if not frames:
            reference = wcs
            y, x = np.indices(data.shape)
            grid = reference.pixel_to_world(x, y)
            aligned = native
        else:
            x, y = wcs.world_to_pixel(grid)
            h, w = data.shape
            valid = (x >= -.5) & (x < w-.5) & (y >= -.5) & (y < h-.5)
            j, i = (np.floor(v[valid]+.5).astype(int) for v in (y, x))
            canvas = np.zeros(valid.shape, dtype=data.dtype)
            mask = np.ones(valid.shape, dtype=bool)
            canvas[valid], mask[valid] = data[j, i], bad[j, i]
            aligned = frame(canvas, mask, reference, sky)
        frames.append(dict(name=Path(path).name, native=native, sky=aligned,
                           unit=stamp['SCI'].header.get('BUNIT', 'unknown')))
    if not frames:
        raise ValueError('No exposures')
    payload = dict(items=items, first=first, frames=frames, catalog=Path(catalog).name,
                   photometry=Path(photometry).name if photometry else 'none')
    raw = json.dumps(payload, allow_nan=False).replace('<', '\\u003c')
    with Path(out).open('x', encoding='utf8') as stream:
        stream.write(PAGE.replace('PAYLOAD', raw))
    return payload


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Roman | Blink atlas</title><style>
body{background:#0c1524;color:#e4ebf6;font:15px system-ui;margin:3vw}h1,h2{font-weight:500}
button,select{background:#213551;color:white;border:1px solid #436184;border-radius:6px;padding:8px;margin:3px}
button:hover,button.active{background:#10605e}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:24px}
section{min-width:0;overflow:auto}svg{width:100%;background:black}image{image-rendering:pixelated}g{cursor:pointer}
table{border-collapse:collapse;font:13px monospace}td,th{text-align:left;white-space:nowrap;padding:6px;border-bottom:1px solid #28374c}
th,small{color:#7ee4d2}#strip img{width:74px;vertical-align:middle}#strip{margin:10px 0}p{overflow-wrap:anywhere}
</style><h1>Roman / Blink atlas</h1><main><section>
<button id="prev">Previous</button><button id="play">Blink</button><button id="next">Next</button>
<select id="mode"><option value="sky">Sky aligned</option><option value="native">Native pixels</option></select>
<label><input id="marks" type="checkbox" checked>Markers</label><p id="status"></p>
<svg id="view" xmlns="http://www.w3.org/2000/svg"></svg><div id="strip"></div>
<small>Independent asinh stretch · black = masked or uncovered · nearest-neighbor sky preview only</small>
</section><section><h2>Candidate report</h2><select id="pick"></select><p id="loc"></p>
<div id="summary"></div><h2 id="count"></h2><div id="details"></div><p id="origin"></p></section></main>
<script>
const d=PAYLOAD, el=id=>document.getElementById(id), pick=el('pick'), view=el('view');
let n=0,timer=null;
function node(tag,parent,value){let e=document.createElement(tag);parent.append(e);e.textContent=value??'';return e}
function svg(tag,attrs){let e=document.createElementNS(view.namespaceURI,tag);for(let k in attrs)e.setAttribute(k,attrs[k]);return e}
function table(id,rows){let box=el(id);box.replaceChildren();if(!rows.length)return;
 let t=node('table',box),head=node('tr',t),keys=Object.keys(rows[0]);keys.forEach(k=>node('th',head,k));
 for(let row of rows){let tr=node('tr',t);keys.forEach(k=>node('td',tr,row[k]))}}
function report(){let r=d.items[pick.selectedIndex];table('summary',Object.entries(r.info).map(([Field,Value])=>({Field,Value})));
 el('count').textContent='Measurements / '+r.measurements.length;table('details',r.measurements);draw()}
function draw(){let f=d.frames[n],a=f[el('mode').value],s=Math.max(a.width,a.height)/60;
 el('status').textContent=`${n+1} / ${d.frames.length}   ${f.name} · ${f.unit} · ${a.masked} masked`;
 view.setAttribute('viewBox',`0 0 ${a.width} ${a.height}`);view.replaceChildren(svg('image',{href:a.url,width:a.width,height:a.height}));
 let p=a.points[pick.selectedIndex];el('loc').textContent=p?`Display pixel (zero-based, lower left): ${(p[0]-.5).toFixed(2)}, ${(a.height-p[1]-.5).toFixed(2)}`:'Outside display';
 if(el('marks').checked)a.points.forEach((pt,i)=>{if(!pt)return;let [x,y]=pt,c=i===pick.selectedIndex?'#ffb448':'#66f8ea',g=svg('g',{});
 g.append(svg('circle',{cx:x,cy:y,r:s,stroke:c,'stroke-width':s*.18,fill:'transparent'}));let t=svg('text',{x:x+s,y:y-s,fill:c,'font-size':s*1.4});
 t.textContent=d.items[i].label.split(' ')[0];g.append(t);g.onclick=()=>{pick.selectedIndex=i;report()};view.append(g)});
 [...el('strip').children].forEach((b,i)=>b.classList.toggle('active',i===n))}
function step(k){n=(n+k+d.frames.length)%d.frames.length;draw()}
d.items.forEach(r=>node('option',pick,r.label));pick.selectedIndex=d.first;pick.onchange=report;
d.frames.forEach((f,i)=>{let b=node('button',el('strip'),i+1+' ');node('img',b).src=f.sky.url;b.title=f.name;b.onclick=()=>{n=i;draw()}});
el('origin').textContent='Catalog: '+d.catalog+' · Photometry: '+d.photometry;
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);el('mode').onchange=el('marks').onchange=draw;
el('play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>step(1),650);el('play').textContent=timer?'Pause':'Blink'};report();
</script></html>'''


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('images', nargs='+', type=Path)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--photometry', type=Path)
    p.add_argument('--source', help='Initial rank_id or source_id')
    p.add_argument('--center', type=float, nargs=2, metavar=('RA', 'DEC'))
    p.add_argument('--size', type=int, default=201)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(argv)
    try:
        data = build(**vars(a))
        print(a.out, len(data['frames']), 'frames,', len(data['items']), 'candidates')
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
