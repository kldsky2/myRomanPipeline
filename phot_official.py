"""Exposure-level Roman WFI reference photometry; never seeds the blind search."""
from pathlib import Path
import re
import shutil
from contextlib import closing
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import coord

COLUMNS = 'label ra dec psf_flux psf_flux_err psf_flags warning_flags image_flags image_flags2'.split()


def fetch(name, directory):
    """Stream the exact public product to an isolated staging area for random access."""
    from astroquery.mast import MastMissions
    if not re.fullmatch(r'r[0-9A-Za-z_]+(?:_cal[.]asdf|_cat[.]parquet)', name):
        raise ValueError('Unexpected archive product name')
    dest = directory / name
    try:
        client=MastMissions(mission='roman')
        if hasattr(client,'get_product'):
            with closing(client.get_product(name)) as src, dest.open('xb') as out:
                shutil.copyfileobj(src,out,1024*1024)
        else:
            # Older astroquery: use the Roman MAST product service directly.
            from urllib.parse import urlsplit,unquote
            import requests
            endpoint=coord.LIST_API.rsplit('/',1)[0]+'/get_product_dl_info'
            with requests.get(endpoint,params={'product_name':coord.PREFIX+name},
                              timeout=(10,30),allow_redirects=False) as req:
                if req.status_code!=200:raise OSError('Missing MAST product')
                url=req.json()['url']
            u=urlsplit(url)
            if (u.scheme!='https' or not re.fullmatch(r'[a-z0-9.-]+[.]amazonaws[.]com(?::443)?',u.netloc)
                    or unquote(u.path.split('/')[-1])!=name):
                raise ValueError('Unexpected product URL')
            with requests.get(url,stream=True,timeout=(10,90),allow_redirects=False) as req:
                if req.status_code!=200:raise OSError('Product read failed')
                size=int(req.headers['Content-Length'])
                with dest.open('xb') as out:
                    for chunk in req.iter_content(1024*1024):out.write(chunk)
                if dest.stat().st_size!=size:raise OSError('Truncated product')
        with dest.open('rb') as stream:
            if not stream.read(10).startswith(b'#ASDF' if name.endswith('.asdf') else b'PAR1'):
                raise ValueError('Invalid file signature')
    except Exception as exc:
        raise OSError(f'MAST read failed for {name} ({type(exc).__name__}); use mounted --local/--l4 data') from None
    return dest


def lookup(paths, root):
    if root is not None:
        if not root.is_dir():
            raise ValueError('Missing --l4 directory')
        roots = {root}
    else:
        roots = set()
        for file in paths:
            p = Path(file)
            roots.add(p.parent)
            for parent in p.parents:
                if parent.name.lower() == 'l2':
                    roots.add(parent.parent/'L4')
                    break
    found = {}
    wanted = {Path(f).name.replace('_cal.asdf','_cat.parquet') for f in paths}
    for folder in roots:
        for f in folder.rglob('*_cat.parquet'):
            if f.name not in wanted:
                continue
            if f.name in found and f.resolve() != found[f.name]:
                raise ValueError('Duplicate L4 product: '+f.name)
            found[f.name] = f.resolve()
    return found


def read_l4(cat, path, info):
    import asdf
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(cat)
    meta = pf.metadata.metadata or {}
    get = lambda k: meta.get(k.encode(), b'').decode()
    with asdf.open(path, lazy_load=True) as af:
        m = af['roman']['meta']
        tests = {'image.filename': path.name.replace('_cal.', '_uncal.'),
                 'instrument.detector': m['instrument']['detector'],
                 'instrument.optical_element': m['instrument']['optical_element'],
                 'exposure.start_time': str(m['exposure']['start_time'])}
        for k, expected in tests.items():
            if get('roman.meta.'+k) != expected:
                raise ValueError('L4 parent mismatch: '+k)
    info.update(epsf=get('roman.meta.ref_file.epsf'), context=get('roman.meta.ref_file.crds.context'),
                version=get('source_catalog.versions.romancal'))
    for col in ['psf_flux','psf_flux_err']:
        if 'name: '+col+', unit: nJy' not in get('table_meta_yaml'):
            raise ValueError('Unverified nJy column: '+col)
    return pf.read(columns=COLUMNS).to_pandas()


def rerun(path, info):
    import romancal
    from romancal.source_catalog import SourceCatalogStep
    cat, seg = SourceCatalogStep.call(str(path), fit_psf=True, save_results=False)
    info.update(version=romancal.__version__)
    try:
        tab = cat.source_catalog
        for k in ('psf_flux','psf_flux_err'):
            if str(tab[k].unit) != 'nJy':
                raise ValueError('Unknown RomanCal PSF units')
        return tab[COLUMNS].to_pandas()
    finally:
        for product in (cat,seg):
            if hasattr(product,'close'):
                product.close()


def collect(paths, local, remote, opt, folder, cache):
    center = SkyCoord(opt.ra,opt.dec,unit='deg')
    results, log = [], []
    for file in paths:
        path=Path(file)
        name=path.name.replace('_cal.asdf','_cat.parquet')
        info=dict(file=path.name, band=coord.band(path,2), status='unavailable', product=name, errors=[])
        log.append(info)
        methods = ['archive','rerun'] if opt.official=='auto' else [opt.official]
        for method in methods:
            try:
                if method=='archive':
                    cat = local.get(name)
                    if cat is None and remote and not opt.l4:
                        cat=fetch(name,cache)
                    if cat is None:
                        raise FileNotFoundError('No matching L4 file')
                    df=read_l4(cat,path,info)
                else:
                    for k in ('version','context','epsf'):
                        info.pop(k,None)
                    df=rerun(path,info)
                if not df.label.is_unique or df.label.isna().any():
                    raise ValueError('Invalid labels')
                finite = np.isfinite(df.ra) & np.isfinite(df.dec)
                info['invalid_position']=int((~finite).sum())
                if len(df) and not finite.any():
                    raise ValueError('No finite official coordinates')
                df=df[finite].copy()
                dist=center.separation(SkyCoord(df.ra,df.dec,unit='deg')).arcsec
                df=df[dist<=opt.radius].rename(columns={'ra':'official_ra','dec':'official_dec'}).copy()
                df['file']=path.name
                df['band']=info['band']
                df['origin']=method
                info.update(status=method, rows=len(df))
                if method=='archive' and opt.epsf_dir:
                    try:
                        from phot_scene import reconstruct
                        key=Path(info['epsf']).name
                        if not re.fullmatch(r'roman_wfi_epsf_[0-9]+[.]asdf',key):
                            raise ValueError('No catalog ePSF reference')
                        candidates=list(opt.epsf_dir.rglob(key))
                        if len(candidates)!=1:raise ValueError('Expected one local '+key)
                        info['reconstructed_stars']=reconstruct(path,cat,candidates[0],folder)
                    except Exception as exc:
                        info['errors'].append('L4 reconstruction unavailable: '+type(exc).__name__)
                results.append(df)
                break
            except Exception as exc:
                # No raw URLs, signed query strings or credential-bearing messages.
                msg=str(exc) if isinstance(exc,(ValueError,FileNotFoundError)) and '://' not in str(exc) else ''
                info['errors'].append(method+': '+type(exc).__name__+' '+msg[:120])
        print(path.name,info['status'],info['errors'],flush=True)
    pd.DataFrame(log).to_csv(folder/'availability.csv',index=False)
    table=pd.concat(results,ignore_index=True) if results else pd.DataFrame(columns=['official_ra','official_dec','file','band','origin']+COLUMNS[:1]+COLUMNS[3:])
    table.to_csv(folder/'catalog.csv',index=False)
    return table,log
