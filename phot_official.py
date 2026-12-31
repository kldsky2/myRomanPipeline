"""Exposure-level Roman WFI reference photometry; never seeds the blind search."""
from pathlib import Path
import re
import tempfile
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import roman_coord as coord

COLUMNS = 'label ra dec psf_flux psf_flux_err psf_flags warning_flags image_flags image_flags2'.split()


def product_url(session, name):
    from urllib.parse import urlsplit, unquote
    endpoint=coord.LIST_API.rsplit('/',1)[0]+'/get_product_dl_info'
    with session.get(endpoint,params={'product_name':coord.PREFIX+name},
                     timeout=(10,30),allow_redirects=False) as req:
        if req.status_code!=200:
            raise OSError('MAST metadata HTTP '+str(req.status_code))
        url=req.json()['url']
    u=urlsplit(url)
    if (u.scheme!='https' or not re.fullmatch(r'[a-z0-9.-]+[.]amazonaws[.]com(?::443)?',u.netloc)
            or unquote(u.path.split('/')[-1])!=name):
        raise ValueError('Unexpected product URL')
    return url


def public_url(session,name):
    # Only use the exact public object; never follow redirects or log signed URLs.
    level=2 if name.endswith('.asdf') else 4
    return f'https://stpubdata.s3.amazonaws.com/roman/public/{int(name[1:6])}/L{level}/{name}'


def fetch(name, directory):
    """Stage original bytes, never an already parsed AsdfFile from get_product."""
    if not re.fullmatch(r'r[0-9]{19}_[0-9]{4}_wfi[0-9]{2}_f[0-9]{3}(?:_cal[.]asdf|_cat[.]parquet)',name):
        raise ValueError('Unexpected archive product name')
    dest=directory/name
    if dest.exists() or dest.is_symlink():raise FileExistsError(name)
    failures=[]
    for resolver in (product_url,public_url):
        try:
            return _stage(name,directory,dest,resolver)
        except OSError as exc:
            failures.append(str(exc))
    raise OSError('; '.join(failures)+'; use mounted --local/--l4 data') from None


def _stage(name,directory,dest,resolver):
    stage='metadata'
    try:
        with coord.public_session() as session, tempfile.TemporaryDirectory(dir=directory) as tmp:
            url=resolver(session,name)
            stage='product'
            part=Path(tmp)/name
            with session.get(url,stream=True,timeout=(10,90),allow_redirects=False) as req:
                if req.status_code!=200:raise OSError('HTTP '+str(req.status_code))
                size=int(req.headers['Content-Length'])
                with part.open('xb') as out:
                    for chunk in req.iter_content(1024*1024):out.write(chunk)
            stage='length check'
            if size<10 or part.stat().st_size!=size:raise ValueError('Truncated product')
            stage='format check'
            with part.open('rb') as stream:
                if not stream.read(10).startswith(b'#ASDF' if name.endswith('.asdf') else b'PAR1'):
                    raise ValueError('Invalid signature')
                if name.endswith('.parquet'):
                    stream.seek(-4,2)
                    if stream.read()!=b'PAR1':raise ValueError('Invalid footer')
            part.rename(dest)
    except Exception as exc:
        reason=str(exc) if re.fullmatch(r'(MAST metadata )?HTTP [0-9]{3}',str(exc)) else type(exc).__name__
        raise OSError(f'{resolver.__name__} {stage} failed for {name} ({reason})') from None
    return dest


def backgrounds(opt, log):
    """Match local images only after catalog selection; never stage or filter the catalog by L2."""
    import sys
    roots = [Path(p).expanduser() for p in opt.local or []]
    if not roots and opt.l4:
        root = opt.l4.absolute()
        level = next((p for p in (root,*root.parents) if p.name.lower()=='l4'),root)
        roots = [level.parent/'L2']
    wanted = [r['file'] for r in log if r['status']=='archive']
    matches = {name:set() for name in wanted}
    for root in roots:
        for path in (root.rglob('*_cal.asdf') if root.is_dir() else [root]):
            if path.name in matches and path.is_file():
                matches[path.name].add(str(path.absolute()))
    paths = [next(iter(matches[name])) for name in wanted if len(matches[name])==1]
    if len(paths)<len(wanted):
        print(f'WARNING: unique local L2 backgrounds for {len(paths)}/{len(wanted)} exposures; '
              'L4 catalogs retained. Check --local or sibling L2.',file=sys.stderr)
    return paths


def lookup(paths, root, *, optional=False):
    if root is not None:
        if not root.is_dir() and not optional:
            raise ValueError('Missing --l4 directory')
        roots = {root}
    else:
        roots = set()
        for file in paths:
            p = Path(file)
            if not optional:roots.add(p.parent)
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
                if optional:
                    found[f.name] = None
                    continue
                raise ValueError('Duplicate L4 product: '+f.name)
            found[f.name] = f.resolve()
    return found


def read_l4(cat, path, info):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(cat)
    meta = pf.metadata.metadata or {}
    get = lambda k: meta.get(k.encode(), b'').decode()
    if path.is_absolute():
        import asdf
        with asdf.open(path, lazy_load=True) as af:
            m = af['roman']['meta']
            tests = {'image.filename': path.name.replace('_cal.', '_uncal.'),
                     'instrument.detector': m['instrument']['detector'],
                     'instrument.optical_element': m['instrument']['optical_element'],
                     'exposure.start_time': str(m['exposure']['start_time'])}
            for k, expected in tests.items():
                if get('roman.meta.'+k) != expected:
                    raise ValueError('L4 parent mismatch: '+k)
    else:
        # L4-only: never open an image to validate the exposure identity.
        if (get('roman.meta.image.filename')!=path.name.replace('_cal.', '_uncal.') or
                get('roman.meta.instrument.optical_element')!=coord.band(path,2) or
                get('roman.meta.instrument.detector').lower()!=path.name.split('_')[-3].lower()):
            raise ValueError('L4 product name / metadata mismatch')
    info['start_time']=get('roman.meta.exposure.start_time')
    info['region']=get('roman.meta.wcsinfo.s_region')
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
        info['start_time']=str(cat.meta.get('exposure',{}).get('start_time',''))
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
                    if name in local and cat is None:
                        raise ValueError('Duplicate L4 product: '+name)
                    if cat is None and remote and not opt.l4:
                        cat=fetch(name,cache)
                    if cat is None:
                        raise FileNotFoundError('No matching L4 file')
                    if opt.method in ('official','crowdscope','l4'):
                        info['catalog_path']=str(Path(cat).absolute())
                    df=read_l4(cat,path,info)
                else:
                    for k in ('version','context','epsf'):
                        info.pop(k,None)
                    df=rerun(path,info)
                if opt.method=='l4' and info.get('region') and not coord.inside((opt.ra,opt.dec),info['region']):
                    info['status']='outside'
                    break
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
                df['start_time']=info.get('start_time','')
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