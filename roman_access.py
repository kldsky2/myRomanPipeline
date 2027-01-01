"""Project-local references. No traversal of the server or implicit transfer."""
import os, json, tempfile, hashlib, fcntl, re
from collections import Counter
from pathlib import Path
from roman_archive import public_key, require, relative
from roman_cloud import cloud_ref, open_cloud


def index(root):
    file=root/'data_access.json'
    require(not file.is_symlink(),'Unsafe access index')
    if not file.exists():return {}
    doc=json.loads(file.read_text(encoding='utf8'))
    require(doc.get('writer')=='roman.access.1','Unrelated data_access.json')
    return doc['records']


def validate(path,f):
    require(path.is_file() and os.access(path,os.R_OK) and path.name==f['name'],'Not a readable matching product')
    require(f['size'] and path.stat().st_size==f['size'],'Unknown or different product size')
    if f.get('sha256'):
        with path.open('rb') as stream:
            h=hashlib.sha256()
            for block in iter(lambda:stream.read(1048576),b''):h.update(block)
        require(h.hexdigest()==f['sha256'],'Product checksum mismatch')


NEXUS=Path('/s3/stpubdata')


def mounted_key(f):
    """Mounted namespace only; do not broaden the network resolver allowlist."""
    key=public_key(f)
    if key:return key
    name=f['name'];level=f['level']
    if f['access']!='PUBLIC' or not f['size']:return None
    frame=r'r(\d{5})\d{14}_\d{4}_wfi(?:0[1-9]|1[0-8])_f\d{3}_'
    tile=r'r(\d{5})_p_v\d{14}_\d{3}[mp]\d{2}x\d+y\d+_f\d{3}_'
    patterns={'2':[frame+r'(?:cal\.asdf|wcs\.asdf|preview\.png|thumb\.png)'],
              '3':[tile+r'(?:coadd\.asdf|asn\.json|preview\.png|thumb\.png)'],
              '4':[stem+r'(?:cat\.parquet|segm\.asdf)' for stem in (frame,tile)]}
    for pattern in patterns.get(level,[]):
        match=re.fullmatch(pattern,name)
        if match and int(match[1]):return f'roman/public/{int(match[1])}/L{level}/{name}'


def locate(roots,rel,f):
    key=mounted_key(f)
    for base in roots:
        if base==NEXUS:
            options=[base/key] if key else []
        else:
            options=[base/rel,base/rel.parent.name/f['name'],base/f['name']]
            if key:options.extend([base/key,base/Path(key).relative_to('roman/public')])
        for path in options:
            if not path.exists():continue
            source=path.resolve(strict=True)
            require(source.is_relative_to(base),'Source escapes declared root')
            validate(source,f)
            return source


def prepare(a,m,jobs):
    require(jobs,'No products selected')
    root=a.out.absolute()
    require('..' not in a.out.parts and not any(p.is_symlink() for p in [root,*root.parents]),'Unsafe output directory')
    sources=[] if a.access=='cloud' else (a.roots or os.getenv('ROMAN_LINK_ROOT','').split(os.pathsep))
    roots=[Path(p).expanduser().resolve(strict=True) for p in sources if p]
    if a.access!='cloud' and not roots and (NEXUS/'roman/public').is_dir():
        public=(NEXUS/'roman/public').resolve(strict=True)
        require(public==NEXUS/'roman/public','Unexpected Nexus alias; supply a trusted --from explicitly')
        roots=[NEXUS]
        print('Nexus mounted source:',public)
    require(all(p.is_dir() for p in roots),'Expected readable source directories')
    root.mkdir(parents=True,exist_ok=True)
    counts=Counter();bad=0
    with os.fdopen(os.open(root/'.access.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW|os.O_NONBLOCK,0o600),'r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=index(root)
        for f,_ in jobs:
            rel=relative(m,f);dest=root/rel
            row=dict(name=f['name'],size=f['size'],kind=f['kind'],level=f['level'],band=rel.parent.name,parents=f['parents'])
            try:
                require(not any(p.is_symlink() for p in dest.parents),'Unsafe output directory')
                if a.repair and dest.is_symlink() and not dest.exists():
                    old=records.get(str(rel),{})
                    require(old.get('mode')=='LINK' and old.get('target')==os.readlink(dest),'Unmanaged link')
                    source=locate(roots,rel,f)
                    require(source is not None,'Missing replacement')
                    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                        new=Path(tmp)/'replacement';new.symlink_to(source)
                        require(dest.is_symlink() and os.readlink(dest)==old['target'],'Changed link')
                        new.replace(dest)
                if os.path.lexists(dest):
                    source=dest.resolve(strict=True)
                    validate(source,f)
                    row.update(mode='LINK' if dest.is_symlink() else 'LOCAL',target=str(source))
                else:
                    source=None if a.access=='cloud' else locate(roots,rel,f)
                    if source:
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        require(not any(os.path.lexists(str(dest)+x) for x in ('.part','.state.json','.lock')),'Existing transfer state')
                        dest.symlink_to(source)
                        require(dest.samefile(source),'Link verification failed')
                        row.update(mode='LINK',target=str(source))
                    else:
                        if roots==[NEXUS] and f['level']=='1':
                            require(False,'No automatic L1 path; use --from with an existing L1 directory')
                        require(a.access!='link','Missing mounted product: '+str(mounted_key(f)) if roots==[NEXUS] else 'No readable source; specify --from DIR or ROMAN_LINK_ROOT')
                        row.update(mode='CLOUD',ref=cloud_ref(f))
                        if a.cloud_meta:
                            with open_cloud(f) as af:
                                print(f['name'],'ASDF tree:',sorted(af.tree.keys()))
                counts[row['mode']]+=1
                records[str(rel)]=row
                if a.verbose:print(f['id'],row['mode'],dest if row['mode']!='CLOUD' else row['ref']['s3_uri'])
            except Exception as exc:
                bad+=1
                if bad<=5 or a.verbose:print('Unavailable',f['id'],f['name'],str(exc) if type(exc) is ValueError or type(exc).__name__=='Invalid' else type(exc).__name__)
        with tempfile.NamedTemporaryFile(mode='w',dir=root,delete=False) as fp:
            json.dump(dict(writer='roman.access.1',records=records),fp,indent=2)
        Path(fp.name).replace(root/'data_access.json')
    print('Access:',dict(counts),'| unavailable',bad,'| no download fallback |',root/'data_access.json')
    if counts['CLOUD']:print('CLOUD references are not local files. Availability unverified unless explicitly probed.')
    return int(bool(bad or m.get('gaps')))
