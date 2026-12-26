"""Offline metadata verification for a coordinate-selected WFI mosaic."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import roman_coord as coord


def check(root, ra, dec, script=None):
    def load(name): return json.loads((root / name).read_text(encoding='utf8'))
    require = coord.check
    cfg, summary = load('config.json'), load('summary.json')
    script = script or Path(__file__).with_name('wfi_stage1.py')
    require(hashlib.sha256(script.read_bytes()).hexdigest()==cfg['script'], 'script mismatch')
    require((cfg.get('ra'),cfg.get('dec'))==coord.validate(ra,dec), 'coordinate mismatch or unbound legacy run')
    names = [Path(x[0]).name for x in cfg['files']]
    refs = [Path(x[0]).name for x in cfg['l3_files']]
    bands = {coord.band(n,2) for n in names}
    require(names and None not in bands and len(set(names))==len(names), 'invalid L2 manifest')
    require(not summary['errors'] and set(summary['stats'])==bands, 'incomplete bands')
    require(set(summary['skipped_l3'])==bands-{coord.band(n,3) for n in refs}, 'L3 gaps')
    rows=[]
    if (root/'L3_compare.csv').is_file():
        with (root/'L3_compare.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    require(len(rows)==summary['archive_comparisons']==len(refs)==len(set(refs)) and
            sorted(r['name'] for r in rows)==sorted(refs), 'L3 manifest mismatch')
    metrics = [load(p.name) for p in root.glob('*_metrics.json')]
    require(sorted(m['name'] for m in metrics)==sorted(refs), 'missing/extra metrics')
    for b in sorted(bands):
        s = summary['stats'][b]
        meta, = root.glob(b+'_*/official_meta.json')
        info = load(meta.relative_to(root))
        used = {Path(i['path']).name for i in info['inputs']}
        require(info['band']==b and info['versions']['romancal']==cfg['version'] and
                used=={n for n in names if coord.band(n,2)==b}, b+' inputs')
        h=info['nexp_hist']
        require(len(h)==len(used)+1 and min(h)>=0 and sum(h)==math.prod(info['shape']) and
                sum(h[1:])==s['valid'] and sum(h[2:])==s['overlap'] and
                not info['weighted_nonfinite'] and 0<=s['target_nexp']<=len(used), b+' coverage')
        print(b, 'valid', s['valid'], 'target_nexp', s['target_nexp'])
        for row in rows:
            if coord.band(row['name'],3)!=b: continue
            m, = [v for v in metrics if v['name']==row['name']]
            n=m['common_pixels']
            require(row['band']==m['band']==b and m['custom_pixels']==s['valid'] and
                    0<n<=min(s['valid'],m['reference_pixels_in_grid']) and
                    math.isclose(n*cfg['scale']**2/3600,m['common_arcmin2']) and
                    int(row['common_pixels'])==n and float(row['clipped_pearson'])==m['clipped_pearson'], b+' comparison')
            same = set(m['members'])==used if m['members'] else None
            require(same is m['input_match'], b+' membership')
            print(b, 'common_pixels',n,'same_inputs',same)
    print('PASS: metadata only; L3 comparisons:',len(rows), 'skipped:',summary['skipped_l3'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python review_mosaic.py 177.00003001549 -62.20691022592 --out ./mosaic
  python review_mosaic.py 177.00003001549 -62.20691022592 --out ./review --script ./saved/wfi_stage1.py
Use the original script if the current file has changed, even for a help-only edit.
A successful check does not establish usable target photometry.""")
    from roman_coord import coordinate_float
    p.add_argument('ra',type=coordinate_float,help='ICRS right ascension in decimal degrees'); p.add_argument('dec',type=coordinate_float,help='ICRS declination in decimal degrees')
    p.add_argument('--out',type=Path,help='Existing mosaic or unpacked review directory')
    p.add_argument('--script',type=Path,help='Exact producing Python file')
    a=p.parse_args()
    try: check(a.out or coord.output(a.ra,a.dec,'stage1'),a.ra,a.dec,a.script)
    except (ValueError,OSError,KeyError) as e: p.error(str(e))