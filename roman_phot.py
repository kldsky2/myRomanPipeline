"""WFI photometry: blind CrowdScope fit followed by an independent L4 comparison."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import coord


def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,epilog="""
Examples:
  python roman.py phot 267.278701 -27.542513 --radius 30 --out ./photometry
  python roman.py phot 267.278701 -27.542513 --local ./L2 --l4 ./L4 --filters F158 --radius 3 --official archive --out ./small
  python roman.py phot 267.278701 -27.542513 --archive --plan

A/B = matched (within/outside ratio tolerance); C/D = unmatched on one side;
E = review. These are screening flags, not classifications of real stars.
Use summary.json for completeness. See HELP.md for assumptions and limits.
""")
    p.add_argument('ra',type=coord.coordinate_float,help='ICRS longitude in degrees')
    p.add_argument('dec',type=coord.coordinate_float,help='ICRS latitude in degrees')
    p.add_argument('--radius',type=float,default=3,help='Search radius in arcsec, (0,30], default 3')
    p.add_argument('--match',type=float,default=.10,help='Mutual match radius in arcsec, default 0.10')
    p.add_argument('--tolerance',type=float,default=.20,help='Review threshold for abs(CrowdScope/L4 - 1), default 0.20')
    p.add_argument('--local',nargs='+',help='Local L2 files or trees')
    p.add_argument('--archive',action='store_true',help='Force online product discovery')
    p.add_argument('--l4',type=Path,help='Local tree of exposure *_cat.parquet files')
    p.add_argument('--filters',nargs='+',help='Select WFI bands')
    p.add_argument('--official',choices=['auto','archive','rerun'],default='auto',help='Read existing L4, rerun SourceCatalogStep on missing inputs (auto), or force one method')
    p.add_argument('--epsf-dir',type=Path,help='Optional local CRDS tree for five-panel L4 scene reconstructions')
    p.add_argument('--out',type=Path,help='New or empty output directory')
    p.add_argument('--plan',action='store_true',help='List L2 candidates only; do not fit or stage files')
    p.add_argument('--limit',type=int,default=20,help='Nearest CrowdScope sources to plot; zero disables source pages only')
    p.add_argument('--no-figures',action='store_true',help='Write tables without rendering figures')
    o=p.parse_args()
    o.ra,o.dec=coord.validate(o.ra,o.dec)
    if not (0<o.radius<=30 and 0<o.match<=o.radius and 0<=o.tolerance<1 and o.limit>=0):
        p.error('Require 0 < match <= radius <= 30, 0 <= tolerance < 1 and nonnegative limit')
    if o.archive and o.local:p.error('Cannot combine --archive with --local')
    if o.archive:os.environ['ROMAN_ARCHIVE_ONLY']='1'
    if o.l4 and (not o.l4.is_dir() or o.official=='rerun'):p.error('Specify a valid --l4 directory in auto or archive mode')
    if o.epsf_dir and (not o.epsf_dir.is_dir() or o.official=='rerun'):
        p.error('--epsf-dir needs a local directory and archived L4 catalogs')
    return o


def execute(o,out,products,cache,summary):
    import pandas as pd
    import phot_crowd,phot_official,phot_compare
    remote=not Path(products[0]).is_absolute()
    paths=[str(phot_official.fetch(name,cache)) if remote else name for name in products]
    manifest=pd.DataFrame([dict(file=Path(f).name,path=f,band=coord.band(f,2),staged=remote) for f in paths])
    manifest.to_csv(out/'inputs.csv',index=False)
    print('Blind CrowdScope fit:',len(paths),'exposures',flush=True)
    crowd=phot_crowd.run(paths,o.ra,o.dec,o.radius,out/'crowdscope')
    crowd['source_id']=crowd.source_id.map(lambda k: f'C{int(k):06d}')
    if crowd.duplicated(['file','source_id']).any() or set(crowd.file)!=set(manifest.file):
        raise ValueError('Invalid CrowdScope exposure keys')
    crowd.to_csv(out/'crowdscope'/'photometry.csv',index=False)
    refs={} if o.official=='rerun' else phot_official.lookup(paths,o.l4)
    official,log=phot_official.collect(paths,refs,remote,o,out/'official',cache)
    catalog,phot=phot_compare.compare(crowd,official,log,o)
    catalog.to_csv(out/'catalog.csv',index=False)
    phot.to_csv(out/'photometry.csv',index=False)
    phot[phot.status=='mutual'].to_csv(out/'comparison'/'matches.csv',index=False)
    bands=[]
    for band in sorted(manifest.band.unique()):
        v=phot[phot.band==band];r=v.loc[v.strict,'ratio']
        bands.append(dict(band=band,official_rows=int(v.label.count()),mutual=int(v.sep_arcsec.count()),
                          strict=len(r),median_ratio=float(r.median()) if len(r) else None))
    pd.DataFrame(bands).to_csv(out/'comparison'/'bands.csv',index=False)
    n=sum(x['status']!='unavailable' for x in log)
    summary.update(official_exposures=n,official_rows=len(official),sources=len(catalog),
                   mutual=int(phot.sep_arcsec.count()),strict=int(phot.strict.sum()),bands=bands,
                   row_classes=phot.class_code.value_counts().to_dict(),reference_log=log)
    if not o.no_figures:
        from phot_figures import render
        render(out,o.ra,o.dec,o.radius,o.limit)
    if not n:raise ValueError('No usable official exposure catalogs. See official/availability.csv; no comparison claimed.')
    scenes=sum('reconstructed_stars' in x for x in log)
    summary['reconstructed_frames']=scenes
    summary['status']='COMPLETE' if n==len(paths) and (not o.epsf_dir or scenes==n) else 'PARTIAL'
    print(summary['status'],n,'of',len(paths),'official exposures;',summary['mutual'],'pairs;',out)


def main():
    o=arguments()
    out=(o.out or coord.output(o.ra,o.dec,'phot')).absolute()
    if not o.plan and (out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir())))):
        raise ValueError('Use a new or empty --out directory')
    products=sorted(coord.resolve(o.ra,o.dec,local=o.local,filters=o.filters,level=2))
    if not products:raise ValueError('No matching L2 coverage')
    if o.plan:
        for f in products:print(coord.band(f,2),f)
        print(len(products),'L2 inputs; L4 availability not yet verified')
        return
    out.mkdir(parents=True,exist_ok=True)
    for name in ['official','crowdscope','comparison','figures']:(out/name).mkdir()
    summary=dict(status='FAILED',ra=o.ra,dec=o.dec,radius_arcsec=o.radius,match_arcsec=o.match,
                 tolerance=o.tolerance,mode=o.official,inputs=len(products),
                 flux='nJy; CrowdScope finite-template estimates, not aperture corrected')
    try:
        with TemporaryDirectory(dir=out,prefix='.staging-') as cache:
            execute(o,out,products,Path(cache),summary)
    except Exception as exc:
        summary['error_type']=type(exc).__name__
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,ImportError,OSError) as exc:
        sys.exit(str(exc) if '://' not in str(exc) else type(exc).__name__)
