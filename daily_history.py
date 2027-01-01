"""Idempotent per-day snapshots. Keep partial inventories separate from live snapshots."""
from collections import Counter,defaultdict
import json,sqlite3,os,uuid
from daily_sky import write_map,HP,NSIDE


def database(folder):
    folder.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(folder/'Roman_Observations.sqlite',timeout=60)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS observations(day TEXT, exposure TEXT, detector TEXT, band TEXT,
      start TEXT, pid TEXT, metadata TEXT, PRIMARY KEY(day,exposure,detector));
    CREATE INDEX IF NOT EXISTS by_start ON observations(start);
    CREATE TABLE IF NOT EXISTS pixels(pixel INTEGER,exposure TEXT,day TEXT,
      PRIMARY KEY(pixel,exposure,day));
    CREATE INDEX IF NOT EXISTS by_day ON pixels(day);
    CREATE TABLE IF NOT EXISTS snapshots(day TEXT PRIMARY KEY,origin TEXT,checked TEXT);
    CREATE TABLE IF NOT EXISTS changes(day TEXT,checked TEXT,kind TEXT,record TEXT);
    """)
    return con


def record(folder,day,source,now,rows,grid):
    con=database(folder)
    try:
        with con:
            con.execute('BEGIN IMMEDIATE')
            previous=con.execute('SELECT origin FROM snapshots WHERE day=?',(day,)).fetchone()
            if previous and previous[0]=='WFI' and source=='CAOM': return {'history':'kept WFI; fallback report only'}
            old={(e,d):v for e,d,v in con.execute('SELECT exposure,detector,metadata FROM observations WHERE day=?',(day,))}
            new={(r['exposure'],r['detector']):json.dumps(r,sort_keys=True) for r in rows}
            if old and not new: return {'history':'kept previous nonempty snapshot'}
            delta=Counter()
            for key in sorted(set(old)|set(new)):
                if old.get(key)==new.get(key): continue
                kind='NEW' if key not in old else 'MISSING' if key not in new else 'UPDATED'
                delta[kind]+=1
                con.execute('INSERT INTO changes VALUES (?,?,?,?)',(day,now,kind,json.dumps(key)))
            if delta:
                for table in ('observations','pixels'):
                    con.execute('DELETE FROM '+table+' WHERE day=?',(day,))
                con.executemany('INSERT INTO observations VALUES (?,?,?,?,?,?,?)',
                    ((day,r['exposure'],r['detector'],r['band'],r['start'],r['pid'],new[r['exposure'],r['detector']]) for r in rows))
                con.executemany('INSERT OR IGNORE INTO pixels VALUES (?,?,?)',
                    ((p,e,day) for e,ids in grid.items() for p in ids))
            con.execute('INSERT OR REPLACE INTO snapshots VALUES (?,?,?)',(day,source,now))
            return dict(delta)
    finally:con.close()


def export(folder,targets):
    con=database(folder)
    tmp=folder/(uuid.uuid4().hex+'.fits')
    visits=defaultdict(dict)
    try:
        with con:
            con.execute('BEGIN IMMEDIATE')
            from daily_report import table
            fields='pixel ra dec exposures days first_day last_day'
            def repeat_rows():
                top=list(con.execute('SELECT pixel,count(DISTINCT exposure),count(DISTINCT day),min(day),max(day) FROM pixels GROUP BY pixel HAVING count(DISTINCT exposure)>1 ORDER BY 2 DESC,pixel LIMIT 1000'))
                if not top:return
                positions=HP.healpix_to_skycoord([t[0] for t in top])
                for (pix,n,nd,first,last),ra,dec in zip(top,positions.ra.deg,positions.dec.deg):
                    yield dict(pixel=pix,ra=ra,dec=dec,exposures=n,days=nd,first_day=first,last_day=last)
            table(folder/'RepeatedSky.csv',repeat_rows(),fields)
            counts=dict(con.execute('SELECT pixel,count(DISTINCT exposure) FROM pixels GROUP BY pixel'))
            write_map(tmp,counts);os.replace(tmp,folder/'Roman_SkyCoverage.fits')
            if targets[0]:
                import roman_coord as coord
                from daily_sky import geometry
                import numpy as np
                names,sky=targets
                for (raw,) in con.execute('SELECT metadata FROM observations'):
                    r=json.loads(raw)
                    if r.get('geometry')!='FOOTPRINT':continue
                    c,radius,_=geometry(r['region'])
                    for i in np.flatnonzero(c.separation(sky).deg<=radius+1e-7):
                        a,b=sky[i].ra.deg,sky[i].dec.deg
                        if coord.inside((a,b),r['region']):visits[names[i],a,b][r['exposure']]=r['start']
    finally:
        con.close();tmp.unlink(missing_ok=True)
    return [dict(name=k[0],ra=k[1],dec=k[2],exposures=len(v),days=len({t[:10] for t in v.values()}),
                 first=min(v.values()),last=max(v.values())) for k,v in visits.items()]
