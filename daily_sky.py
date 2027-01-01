"""Sparse ICRS HEALPix coverage; catalogue hits use original spherical footprints."""
import csv, math
from collections import defaultdict
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy_healpix import HEALPix
from astropy.io import fits
import roman_coord as coord

NSIDE=4096
HP=HEALPix(nside=NSIDE,order='nested',frame='icrs')
AREA=HP.pixel_area.to_value(u.deg**2)
GC=SkyCoord(0*u.deg,0*u.deg,frame='galactic').icrs


def geometry(region):
    parts=region.upper().split()
    if not parts: raise ValueError('No region')
    shape=parts.pop(0)
    if parts and parts[0]=='ICRS': parts.pop(0)
    v=np.asarray(parts,float)
    if not np.isfinite(v).all():raise ValueError('Invalid footprint')
    if shape=='CIRCLE' and len(v)==3:
        center=SkyCoord(v[0],v[1],unit='deg');radius=v[2];vertices=None
    elif shape=='POLYGON' and len(v)>=6 and len(v)%2==0:
        vertices=SkyCoord(v[::2],v[1::2],unit='deg')
        xyz=vertices.cartesian.xyz.value.mean(axis=1)
        center=SkyCoord(*xyz,representation_type='cartesian').icrs
        center=SkyCoord(center.spherical.lon,center.spherical.lat)
        radius=center.separation(vertices).deg.max()
    else:raise ValueError('Unsupported region')
    if not 0<radius<=2: raise ValueError('Invalid WFI extent')
    return center,radius,vertices


def pixels(center,radius,vertices):
    ids=HP.cone_search_skycoord(center,radius*u.deg)
    pts=HP.healpix_to_skycoord(ids)
    if vertices is None: return ids[center.separation(pts).deg<=radius]
    from matplotlib.path import Path
    c=center.cartesian.xyz.value
    east=np.cross([0,0,1],c);east/=np.linalg.norm(east)
    basis=np.array([east,np.cross(c,east),c])
    def project(points):
        a=basis@points.cartesian.xyz.value
        return (a[:2]/a[2]).T
    return ids[Path(project(vertices)).contains_points(project(pts))]


def catalog(paths):
    names=[]; coords=[]
    for path in paths or []:
        with open(path,encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if not reader.fieldnames or not {'ra','dec'} <= {k.strip().lower() for k in reader.fieldnames}:raise ValueError('Target CSV: name,ra,dec')
            for raw in reader:
                r={k.strip().lower():v for k,v in raw.items()}
                name=r.get('name') or r.get('source') or r.get('id')
                if not name:raise ValueError('Target CSV: name,ra,dec (ICRS degrees)')
                coords.append(coord.validate(float(r['ra']),float(r['dec'])))
                names.append(name)
    return names,SkyCoord([v[0] for v in coords],[v[1] for v in coords],unit='deg')


def coverage(rows,targets,gc=False):
    names,sky=targets
    hits=[]; kept=[]; grid=defaultdict(set);unknown=0
    for r in rows:
        try:
            center,radius,vertices=geometry(r['region'])
        except (ValueError,TypeError,IndexError):
            unknown+=1;r['geometry']='UNKNOWN'
            if not gc:kept.append(r)
            continue
        if gc and center.separation(GC).deg>5: continue
        r.update(geometry='FOOTPRINT',ra=center.ra.deg,dec=center.dec.deg)
        kept.append(r)
        for i in np.flatnonzero(center.separation(sky).deg<=radius+1e-7) if names else ():
            a,b=sky[i].ra.deg,sky[i].dec.deg
            if coord.inside((a,b),r['region']):
                hits.append(dict(name=names[i],ra=a,dec=b,exposure=r['exposure'],start=r['start'],
                                 band=r['band'],detector=r['detector'],pid=r['pid'],match='GEOMETRIC_ONLY'))
        grid[r['exposure']].update(map(int,pixels(center,radius,vertices)))
    return kept,hits,grid,unknown


def write_map(path,counts):
    idx=sorted(counts)
    columns=[fits.Column(name='PIXEL',array=np.asarray(idx,dtype='i8'),format='K'),
             fits.Column(name='NEXP',array=np.asarray([counts[i] for i in idx],dtype='i4'),format='J')]
    table=fits.BinTableHDU.from_columns(columns)
    table.header.update(PIXTYPE='HEALPIX',ORDERING='NESTED',NSIDE=NSIDE,INDXSCHM='EXPLICIT',
                        COORDSYS='C',OBJECT='PARTIAL',METHOD='CENTERS')
    table.writeto(path,checksum=True)
