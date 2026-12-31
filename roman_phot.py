"""WFI photometry: local L4 catalogs, RomanCal reruns and blind CrowdScope fits."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import roman_coord as coord


def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,epilog="""
Examples:
  python roman.py phot 10 -20 --method l4 --l4 ./data/L4 --local ./data/L2
  python roman.py phot 10 -20 --method l4 --l3 ./data/L3 --l4 ./data/L4 --out ./coadd
  python roman.py phot 267.278701 -27.542513 --radius 30 --out ./photometry
  python roman.py phot 267.278701 -27.542513 --local ./L2 --l4 ./L4 --filters F158 --radius 3 --official archive --out ./small
  python roman.py phot 267.278701 -27.542513 --archive --plan
  python roman.py phot 267.278701 -27.542513 --plot-only --out ./photometry --sources C000023 C000056
  python roman.py phot 267.278701 -27.542513 --plot-only --out ./photometry --source-file sources.csv

A/B = matched (within/outside ratio tolerance); C/D = unmatched on one side;
E = review. These are screening flags, not classifications of real stars.
Use summary.json for completeness. See HELP.md for assumptions and limits.
""")
    p.add_argument('ra',type=coord.coordinate_float,help='ICRS longitude in degrees')
    p.add_argument('dec',type=coord.coordinate_float,help='ICRS latitude in degrees')
    p.add_argument('--radius',type=float,default=3,help='Search radius in arcsec, (0,30], default 3')
    p.add_argument('--match',type=float,default=.10,help='Mutual match radius in arcsec, default 0.10')
    p.add_argument('--tolerance',type=float,default=.20,help='Review threshold for abs(CrowdScope/L4 - 1), default 0.20')
    p.add_argument('--local',nargs='+',help='Local L2 files or trees; with --method l4 --l4, optional plot backgrounds (default: sibling L2)')
    p.add_argument('--l3',type=Path,metavar='DIR',help='Local coadd mode for --method l4; separate empty output, no --local, --archive or --plan')
    p.add_argument('--no-l4-compare',action='store_true',help='Disable the default local same-exposure L4 comparison for official/crowdscope (--l4 or sibling L4; no downloads or fallback fits)')
    p.add_argument('--archive',action='store_true',help='Force online product discovery')
    p.add_argument('--l4',type=Path,help='Local tree of exposure *_cat.parquet files')
    p.add_argument('--filters',nargs='+',help='Select WFI bands')
    p.add_argument('--official',choices=['auto','archive','rerun'],help='Read existing L4, rerun SourceCatalogStep on missing inputs (auto), or force one method')
    p.add_argument('--epsf-dir',type=Path,help='Optional local CRDS tree for five-panel L4 scene reconstructions')
    p.add_argument('--out',type=Path,help='New or empty output directory')
    p.add_argument('--plan',action='store_true',help='List input candidates only; do not fit or stage files')
    p.add_argument('--limit',type=int,default=20,help='Nearest CrowdScope sources in atlases; zero disables source pages only')
    p.add_argument('--no-figures',action='store_true',help='Write tables without rendering figures')
    p.add_argument('--max-iterations', type=int, help='CrowdScope outer search rounds (3..12, default 5). Keeps early stop and per-exposure residual grading.')
    p.add_argument('--dq-policy',choices=('strict','official','adaptive'),help=(
        'CrowdScope only, not mosaic/resampling or RomanCal catalog settings. Strict (default): '
        'DQ=DQ2=0. Official: audit DO_NOT_USE-clear candidates, retaining strict precision vetoes '
        '(including saturation). Experimental adaptive: also fit WARM alone at 1/4 weight. '
        'All require finite SCI, positive finite ERR, zero DQ2 and strict PSF training.'))
    p.add_argument('--method','--mode',choices=['l4','official','crowdscope','all','dual'],default='dual',
                   help='l4: read catalogs; official: rerun RomanCal; crowdscope: blind fit; all: three separate branches; dual: legacy auto reference')
    p.add_argument('--plot-only',action='store_true',help='Rebuild reports under an existing --out, using its method and radius')
    p.add_argument('--diagnostics',action='store_true',help='Also create native exposure and individual fit diagnostics (requires L2). Core residual scale: <=3 GOOD, <=5 ACCEPTABLE, <=6 WARNING; <=10 POOR and >10 SEVERE are diagnostic only.')
    select_ids=p.add_mutually_exclusive_group()
    select_ids.add_argument('--sources',nargs='+',metavar='ID',help='CrowdScope IDs in display order, e.g. S0001 C000056')
    select_ids.add_argument('--source-file',type=Path,help='One ID per line or CSV with source_id,alias')
    p.add_argument('--distance-min',type=float,help='Inclusive minimum separation for source plots (arcsec)')
    p.add_argument('--distance-max',type=float,help='Inclusive maximum separation for source plots (arcsec)')
    p.add_argument('--psf-audit',action='store_true',help='Save actual empirical PSF training stars and diagnostics')
    p.add_argument('--bright-check',action='store_true',help='Additional held-out bright-star experiment; does not replace the fitted template')
    p.add_argument('--psf-min-sn',type=float,help='Training peak S/N > threshold (default 12; minimum 8)')
    p.add_argument('--psf-max-stars',type=int,help='Training star cap per exposure, 16..14000')
    p.add_argument('--psf-exclude',type=float,help='Central exclusion radius in detector pixels (default 90)')
    p.add_argument('--rank-from',type=Path,help='Plot an existing single-method run in a new --out, without refitting. Requires matching coordinates and radius.')
    o=p.parse_args()
    if o.rank_from and (o.archive or o.plot_only or o.no_figures or o.l3 or o.plan or o.filters or not o.out or o.method not in ('l4','official','crowdscope') or o.psf_audit or o.diagnostics or o.dq_policy or o.max_iterations):
        p.error('--rank-from requires --method l4/official/crowdscope, --out and no new fit options')
    if o.l3 and (o.method!='l4' or not o.l3.is_dir() or o.local or o.archive or o.plan or o.plot_only):
        p.error('--l3 requires --method l4 and a local directory; incompatible with --local, --archive, --plan or --plot-only')
    if o.no_l4_compare and (o.method not in ('official','crowdscope') or o.plot_only):
        p.error('--no-l4-compare requires a new official or crowdscope run')
    if o.max_iterations is not None and (not 3 <= o.max_iterations <= 12 or o.plot_only or o.method in ('l4','official')):
        p.error('--max-iterations requires a new CrowdScope search and a value from 3 to 12')
    o.max_iterations = o.max_iterations or 5
    if o.dq_policy and (o.method in ('official','l4') or o.plot_only):
        p.error('--dq-policy applies only to new CrowdScope fits')
    o.dq_policy=o.dq_policy or 'strict'
    o.training=None
    if o.psf_audit or o.bright_check or any(v is not None for v in [o.psf_min_sn,o.psf_max_stars,o.psf_exclude]):
        if o.method in ('l4','official') or o.plot_only or o.plan:p.error('Training requires a new CrowdScope fit')
        params=dict(min_sn=12. if o.psf_min_sn is None else o.psf_min_sn,
                    max_stars=900 if o.psf_max_stars is None else o.psf_max_stars,
                    exclude=90. if o.psf_exclude is None else o.psf_exclude,bright_check=o.bright_check,tables_only=o.no_figures)
        if not (8<=params['min_sn']<float('inf') and 16<=params['max_stars']<=14000 and 0<=params['exclude']<1203):
            p.error('Invalid PSF training settings')
        o.training=params
    o.interval=None
    if o.distance_min is not None or o.distance_max is not None:
        import math
        lo=0. if o.distance_min is None else o.distance_min
        hi=o.distance_max
        if not math.isfinite(lo) or lo<0 or (hi is not None and (not math.isfinite(hi) or hi<lo)):
            p.error('Require finite 0 <= distance-min <= distance-max')
        if o.sources or o.source_file or o.method in ('l4','official') or o.plan or o.no_figures or o.diagnostics or o.epsf_dir:
            p.error('Distance cuts require standard CrowdScope plots without explicit IDs')
        o.interval=(lo,hi)
    o.selection=None
    if o.sources or o.source_file:
        if o.method in ('l4','official') or o.no_figures or o.plan or o.diagnostics or o.epsf_dir:
            p.error('Named plots require CrowdScope and standard figure mode')
        from phot_named import selection
        o.selection=selection(o.sources,o.source_file)
    o.ra,o.dec=coord.validate(o.ra,o.dec)
    if not (0<o.radius<=30 and 0<o.match<=o.radius and 0<=o.tolerance<1 and o.limit>=0):
        p.error('Require 0 < match <= radius <= 30, 0 <= tolerance < 1 and nonnegative limit')
    if o.archive and o.local:p.error('Cannot combine --archive with --local')
    if o.archive:os.environ['ROMAN_ARCHIVE_ONLY']='1'
    if o.method!='dual' and o.official:p.error('--official is only for legacy dual mode')
    if o.plot_only and (not o.out or o.local or o.archive or o.l4 or o.plan or o.no_figures or o.diagnostics or o.epsf_dir or o.official):
        p.error('--plot-only needs an existing --out, coordinates and optional --limit')
    o.official=o.official or 'auto'
    if o.method=='l4' and o.local and not o.l4:p.error('Local L4 plots require --l4 DIR')
    if o.l4 and o.method not in ('official','crowdscope') and (not o.l4.is_dir() or o.official=='rerun'):
        p.error('Specify a valid L4 directory and an archive-consuming method')
    if o.epsf_dir and (not o.epsf_dir.is_dir() or o.method not in ('all','dual') or o.official=='rerun'):
        p.error('--epsf-dir needs a local directory and a comparison including archived L4')
    return o


def select(o):
    if o.method!='l4':return coord.resolve(o.ra,o.dec,local=o.local,filters=o.filters,level=2)
    wanted={b.upper() for b in o.filters} if o.filters else coord.FILTERS
    coord.check(wanted<=coord.FILTERS,'Unknown WFI filter')
    if o.l4:
        names=[p.name for p in o.l4.rglob('*_cat.parquet')]
        keys=[n.replace('_cat.parquet','_cal.asdf') for n in names]
    else:
        # Metadata only; no L2 image is opened or staged.
        listing=coord.search((o.ra,o.dec))
        if listing['gaps']:print('WARNING: incomplete archive metadata',file=sys.stderr)
        keys={f['name'].replace('_cat.parquet','_cal.asdf') for f in listing['files']}
    return sorted(n for n in keys if coord.band(n,2) in wanted)


def optional_l4(o,out,paths,cache,summary):
    from copy import copy
    import phot_official as ref
    branch=copy(o)
    branch.official='archive'
    folder=out/'l4'
    stats=dict(requested=len(paths),available=0,rows=0)
    summary.setdefault('branches',{})['l4']=stats
    try:
        folder.mkdir(exist_ok=True)
        local=ref.lookup(paths,o.l4,optional=True)
        table,log=ref.collect(paths,local,False,branch,folder,cache)
    except Exception as exc:
        stats['error_type']=type(exc).__name__
        print('WARNING: optional local L4 comparison failed:',type(exc).__name__,file=sys.stderr)
        return None,[]
    n=sum(r['status']=='archive' for r in log)
    stats.update(available=n,rows=len(table))
    summary['source_tables']['l4']='l4/catalog.csv'
    if n<len(paths):
        print(f'WARNING: local same-exposure L4 available for {n}/{len(paths)}; '
              'check --l4 or sibling L4 and l4/availability.csv. No download or fallback fit.',file=sys.stderr)
    return table if n else None,log


def execute(o,out,products,cache,summary):
    import pandas as pd
    import phot_official as ref
    from phot_compare import compare, compare_references
    from copy import copy
    remote=not Path(products[0]).is_absolute()
    do_crowd=o.method in ('crowdscope','all','dual')
    if o.method=='l4':paths=products
    else:
        paths=[]
        for i,name in enumerate(products,1):
            if remote:print('Staging L2',i,'/',len(products),name,flush=True)
            paths.append(str(ref.fetch(name,cache)) if remote else name)
    manifest=pd.DataFrame([dict(file=Path(f).name,path=f if o.method!='l4' else '',band=coord.band(f,2),
                                staged=remote and o.method!='l4') for f in paths])
    manifest.to_csv(out/'inputs.csv',index=False)
    reference,availability=None,[]
    single=o.method in ('official','crowdscope','l4')
    if single:
        summary['source_tables']={}
    if o.method in ('official','crowdscope') and not o.no_l4_compare:
        # Persist independently before fitting; never pass reference rows to either fitter.
        reference,availability=optional_l4(o,out,paths,cache,summary)
    if do_crowd:
        import phot_crowd
        print('Independent CrowdScope fit:',len(paths),'exposures',flush=True)
        summary['training']=o.training
        summary['max_iterations']=o.max_iterations
        summary['dq_policy']=o.dq_policy
        summary['dq_counts']=[]
        summary['residuals']=[]
        crowd=phot_crowd.run(paths,o.ra,o.dec,o.radius,out/'crowdscope',options=o.training,
                             dq_policy=o.dq_policy,tables_only=o.no_figures,dq_counts=summary['dq_counts'],
                             max_iterations=o.max_iterations,residuals=summary['residuals'])
        crowd['source_id']=crowd.source_id.map(lambda k:f'C{int(k):06d}')
        if crowd.duplicated(['file','source_id']).any() or set(crowd.file)!=set(manifest.file):
            raise ValueError('Invalid CrowdScope exposure keys')
        crowd.to_csv(out/'crowdscope'/'photometry.csv',index=False)
        if single:summary['source_tables']['crowdscope']='crowdscope/photometry.csv'
        ok=crowd.flag=='OK'
        summary['sources']=int(crowd.loc[ok,'source_id'].nunique())
        summary['ok_measurements']=int(ok.sum())
        diagnostic=crowd.residual_quality.isin(phot_crowd.DIAGNOSTIC_ONLY)
        summary['diagnostic_only_frames']=int(crowd.loc[diagnostic,'file'].nunique())
        if not ok.any():
            summary.update(status='FAILED',figures='skipped',reason='No OK CrowdScope measurements')
            crowd.to_csv(out/'photometry.csv',index=False)
            if o.diagnostics and not o.no_figures:
                import numpy as np
                from phot_figures import _cached_diagnostic, _save
                summary['figures']='failed'
                for name in manifest.file:
                    stem=Path(name).stem
                    with np.load(out/'crowdscope'/(stem+'.npz'),allow_pickle=False) as z:
                        _save(_cached_diagnostic(z,name),out/'figures'/('diagnostic_'+stem))
                summary['figures']='diagnostics_only'
            raise ValueError(summary['reason']+'; diagnostic tables and caches retained')
    branches={'l4':['l4'],'official':['official'],'crowdscope':[],
              'dual':['dual'],'all':['l4','official']}[o.method]
    refs={}; logs={};partial=bool(do_crowd and diagnostic.any())
    for key in branches:
        branch=copy(o);branch.official={'l4':'archive','official':'rerun','dual':o.official}[key]
        folder=out/('l4' if key=='l4' else 'official')
        local=ref.lookup(paths,o.l4) if branch.official!='rerun' else {}
        df,log=ref.collect(paths,local,remote,branch,folder,cache)
        if single:summary['source_tables'][key]=key+'/catalog.csv'
        log=[r for r in log if r['status']!='outside']
        refs[key],logs[key]=df,log
        n=sum(r['status']!='unavailable' for r in log)
        scenes=sum('reconstructed_stars' in r for r in log)
        partial |= n!=len(log) or not n or bool(branch.epsf_dir and branch.official!='rerun' and scenes!=n)
        summary['branches'][key]=dict(available=n,requested=len(log),rows=len(df),reconstructed=scenes)
        if o.method!='all' and not n:raise ValueError('No usable reference. Check '+str(folder/'availability.csv'))
    if not do_crowd:
        from astropy.coordinates import SkyCoord
        df=refs[o.method].copy()
        df['distance_arcsec']=SkyCoord(o.ra,o.dec,unit='deg').separation(SkyCoord(df.official_ra,df.official_dec,unit='deg')).arcsec
        cat=df.sort_values(['distance_arcsec','file']);phot=cat
    elif not branches:
        from astropy.coordinates import SkyCoord
        cat=crowd[['source_id','ra','dec']].drop_duplicates().copy()
        cat['distance_arcsec']=SkyCoord(o.ra,o.dec,unit='deg').separation(SkyCoord(cat.ra,cat.dec,unit='deg')).arcsec
        cat['class_code']='-';cat=cat.sort_values('distance_arcsec');phot=crowd
    else:
        rows=[];stats=[]
        excluded=set(crowd.loc[diagnostic,'file'])
        grades=crowd.drop_duplicates('file').set_index('file')
        for key in branches:
            # Do not let even a positional match on an excluded frame change class C.
            master,pairs=compare(crowd[~diagnostic],refs[key][~refs[key].file.isin(excluded)],
                                 [r for r in logs[key] if r['file'] not in excluded],o)
            for col in ('residual_quality','residual_scale'):
                pairs[col]=pairs.file.map(grades[col])
            if excluded:
                extra=crowd[diagnostic].assign(status='diagnostic_only',strict=False,class_code='E',ambiguous=False)
                pairs=pd.concat([pairs,extra],ignore_index=True)
            pairs['reference']=key
            if not rows:cat=master
            else:
                cat=cat.merge(master[['source_id','class_code','n_match']].rename(columns={'class_code':'rerun_class','n_match':'rerun_matches'}),on='source_id',validate='1:1')
            rows.append(pairs)
            for band in sorted(manifest.band.unique()):
                v=pairs[pairs.band==band];rat=v.loc[v.strict,'ratio']
                stats.append(dict(reference=key,band=band,official_rows=int(v.label.count()),mutual=int(v.sep_arcsec.count()),
                                  strict=len(rat),median_ratio=float(rat.median()) if len(rat) else None))
        phot=pd.concat(rows,ignore_index=True)
        pd.DataFrame(stats).to_csv(out/'comparison'/'bands.csv',index=False)
        summary['bands']=stats
        if o.method=='all':
            compare_references(refs,logs,o,out)
            if not any(x['available'] for x in summary['branches'].values()):
                raise ValueError('Both reference branches unavailable; see availability tables')
    if do_crowd:
        from phot_rank import ranked,attach
        cat=ranked(cat).drop(columns='display')
        phot=attach(phot,cat)
        attach(crowd,cat).to_csv(out/'crowdscope'/'photometry.csv',index=False)
        if branches:phot[phot.status=='mutual'].to_csv(out/'comparison'/'matches.csv',index=False)
    cat.to_csv(out/'catalog.csv',index=False);phot.to_csv(out/'photometry.csv',index=False)
    summary['status']='PARTIAL' if partial else 'COMPLETE'
    summary['figures']='skipped'
    if not o.no_figures:
        from phot_report import report
        summary['figures']='failed'
        report(out,out/'figures',summary,o.limit,o.selection,o.interval)
        if do_crowd and (o.diagnostics or o.epsf_dir):
            from phot_figures import render
            render(out,o.ra,o.dec,o.radius,o.limit)
        summary['figures']='complete'
        if single:
            try:
                from phot_unified import render
                images=ref.backgrounds(o,logs['l4']) if o.method=='l4' else paths
                primary=crowd if do_crowd else refs[o.method]
                result=render(out,o,images,primary,reference,availability)
                if not isinstance(result,dict):raise TypeError('Expected unified report dictionary')
                json.dumps(result,allow_nan=False)
                summary['unified']=result
            except Exception as exc:
                summary['unified']=dict(status='FAILED',error_type=type(exc).__name__)
                print('WARNING: unified plotting failed:',type(exc).__name__,file=sys.stderr)
    print(summary['status'],summary['branches'],out)


def main():
    o=arguments()
    out=(o.out or coord.output(o.ra,o.dec,'phot')).absolute()
    if o.plot_only:
        from phot_report import redraw
        return redraw(out,o)
    if o.interval and o.interval[0]>o.radius:raise ValueError('Minimum separation exceeds search radius')
    if not o.plan and (out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir())))):
        raise ValueError('Use a new or empty --out directory')
    if o.rank_from:
        from phot_unified import replay
        return replay(out,o,optional_l4)
    if o.l3:
        from phot_unified import render_coadd
        out.mkdir(parents=True,exist_ok=True)
        return render_coadd(out,o)
    products=sorted(select(o))
    if not products:raise ValueError('No matching products')
    if o.plan:
        for f in products:print(coord.band(f,2),f)
        print(len(products),'candidate inputs; coverage and reference availability checked during processing')
        return
    out.mkdir(parents=True,exist_ok=True)
    for name in ['official','l4','crowdscope','comparison','figures']:(out/name).mkdir()
    summary=dict(status='FAILED',ra=o.ra,dec=o.dec,radius_arcsec=o.radius,match_arcsec=o.match,
                 tolerance=o.tolerance,method=o.method,branches={},mode=o.official,inputs=len(products),
                 flux='nJy; CrowdScope finite-template estimates, not aperture corrected')
    try:
        with TemporaryDirectory(dir=out,prefix='.staging-') as cache:
            execute(o,out,products,Path(cache),summary)
    except Exception as exc:
        summary['status']='FAILED'
        summary['error_type']=type(exc).__name__
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,ImportError,OSError) as exc:
        sys.exit(str(exc) if '://' not in str(exc) else type(exc).__name__)