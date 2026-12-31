#!/usr/bin/env python3
"""Coordinate-first Roman WFI tools."""
import argparse, os, sys, subprocess
from pathlib import Path
import roman_coord as coord

ROOT = Path(__file__).resolve().parent
TOOLS = dict(qa='phot_qa.py', archive='roman_archive.py', phot='roman_phot.py', l2='roman_l2.py', preview='wfi_mosaic.py', core='official_core.py',
             mosaic='wfi_stage1.py', review='review_mosaic.py', test='test_rwfi_offline.py')


EXTENSIONS = 'gaia catalog detector cutout psf forced target inject viewer timing difference rapid sed planning spectra shape'.split()
TOOLS.update(summary='roman_summary.py', run='roman_project.py', match='phot_audit.py', doctor='roman_doctor.py')
TOOLS.update({name:'roman_'+name+'.py' for name in EXTENSIONS})


def main():
    args=sys.argv[1:]
    if args and args[0] in TOOLS:
        name=args.pop(0)
    else:
        name='l2'
        if not args or args[0] in ('-h','--help'):
            print('''Roman WFI | Coordinate-based imaging tools

Usage:
  python roman.py [l2|preview|core|mosaic|phot|review] RA DEC [options]
  python roman.py archive RA DEC --save archive.json
  python roman.py archive --manifest archive.json --level 2 4 --plan
  python roman.py qa --run RUN --out NEW [--sources S0001 S0002]
  python roman.py test
  python roman.py STAGE --help

RA and DEC are ICRS decimal degrees (0 <= RA < 360, -90 <= DEC <= 90).
Choose one stage at a time. Omitting the stage runs l2, not the full pipeline.

Stages:
  run      Offline counterpart project: JSON recipe, photometry, matching and QA.
  summary  Local file counts and WFI exposure times by filter (default ./data).
  doctor   Local package inventory without downloads.
  match    Compare L4 centroid and PSF matches to a dual run.
  archive  Query by coordinates or --pid; --list-pids / --pid ID --info.
           Download only from a saved manifest on request.
  l2       Screen individual exposures. See frames.csv and run.json.
           HOLD means that photometry was withheld, not that the flux is zero.
  preview  Make a quick binned image, not a Drizzle science product.
  core     Run ResampleStep by filter. Requires romancal.
  mosaic   Run MosaicPipeline on a common grid. Requires romancal.
  phot     --method l4|official|crowdscope|all|dual (default dual).
           --plot-only redraws a saved run without archive access or fitting.
           --radius ARCSEC, --l4 DIR, --official auto|archive|rerun, --plan.
  review   Check an existing mosaic's metadata, not the pixel values.
  test     Baseline tests. For all installed extensions use unittest discover.
  qa       Inspect cached PSF, residuals and flux ratios offline.

Optional tools (use STAGE -h; different input schemas, see EXTENSIONS.md):
  gaia       Versioned Gaia cones, epoch references, holdout tests and comparisons
  catalog    Local crossmatch or explicit PS1 query
  detector   Ramp, dq, saturation, compare, calibrate (core or full)
  cutout     Celestial FITS/ASDF crop to FITS, grid and ellipse
  psf        STPSF field/grid generation or reference-star checks
  forced     Fixed-position aperture and optional PSF fluxes
  target     Follow Rank.csv IDs or RA DEC on local WFI L2 exposures (offline)
  inject     Paired blank and forced injection trials
  viewer     Local HTML blink, overlays and candidate tables
  timing     Ranked exposure light curves (--top N or --sources); no coadd timing
  rapid      RAPID Rally index, image quicklook and alert light curves (see RAPID.md)
  difference SFFT: search (pair), atlas (cached peaks), build / detect; FITS / GIF
  sed        Ranked SED (--top N or --sources); colors, extinction and Synphot
  planning   Visibility, S/N, check, simulate, review and recovery
  spectra    Rectified stamp extraction, not a grism calibration
  shape      Observed image moments and single Sersic fit

Inputs and outputs:
  --local DIR     Read local L2 data only. Quote paths containing spaces.
  --filters LIST  Select filters separated by spaces, e.g. F106 F158.
  --out DIR       Select a directory relative to your current working
                  directory or use an absolute path. For review, supply an
                  EXISTING mosaic directory. Defaults use coordinates and stage.
  --plan          List L2 inputs only. Use with selection options, not processing
                  options such as --scale or --l3. May query archive metadata.
  --archive       Force MAST discovery instead of local selection. Remote data
                  access requires MastMissions.get_product. Do not mix with --local.
  --l3 DIR        Compare local mosaics to coadds, or use coadds for phot --method l4.
  --rank-from DIR Reuse finished single-method photometry for unified plots (phot).
  --no-l4-compare Skip default local L4 comparison (phot official/crowdscope).
  --rgb R G B     Display exactly these three bands, in red/green/blue order.
  --rgb-mode MODE auto (default), nir, wide, galactic, multi or all.
                  RGB options work with preview, mosaic and mosaic --plot-only.
  --plot-only     Redraw a mosaic offline from saved FITS into a new plots_* folder.
  --resume        Reuse verified bands with matching inputs and compatible code.
  --overwrite     Back up the previous mosaic directory and start a fresh reduction.
                  Mosaic runs also accept an existing empty output directory.

Without --local, the tools search */L2, */data/L2 and */rgb_data under the
parent of the script directory. Local matches do not imply archive completeness.
If nothing matches, the tools query MAST. Set ROMAN_DATA to restrict discovery
to one local tree. Local mosaics skip L3 unless --l3 is supplied.

Examples (run from any project directory; edit the paths for your system):
  R="$HOME/Data/ROMAN/Roman_Pipeline_PY/roman.py"
  DATA="$HOME/Data/ROMAN/4U 1145-619/data/L2"

  # List the matching exposures without writing science products.
  python "$R" 177.00003001549 -62.20691022592 --local "$DATA" --plan

  # Screen two filters. Inspect ./screen/frames.csv before using fluxes.
  python "$R" l2 177.00003001549 -62.20691022592 --local "$DATA" --filters F106 F158 --out ./screen

  # Make a quick preview with a scale of 0.5 arcsec per pixel.
  python "$R" preview 177.00003001549 -62.20691022592 --local "$DATA" --filters F158 --scale 0.5 --out ./quick

  # In a romancal environment, make a mosaic and verify its metadata.
  python "$R" mosaic 177.00003001549 -62.20691022592 --local "$DATA" --filters F158 --scale 0.5 --no-l3 --out ./mosaic
  python "$R" review 177.00003001549 -62.20691022592 --out ./mosaic

  # Redraw without reading exposures or contacting MAST.
  python "$R" mosaic 177.00003001549 -62.20691022592 --out ./mosaic --plot-only

  python "$R" mosaic 267.278701 -27.542513 --out ./mosaic --plot-only --rgb F213 F158 F106
  python "$R" mosaic 267.278701 -27.542513 --out ./mosaic --plot-only --rgb-mode all

  # Query MAST for L2 candidates (network required).
  python "$R" 315.89876969225 45.75153283211 --archive --plan

  # Compare official catalogs and independently fitted PSF photometry.
  python "$R" phot 267.278701 -27.542513 --radius 30 --out ./photometry

  # Run the offline tests.
  python "$R" test''')
            return 0
    if name in ('l2','mosaic','preview','core') and len(args)>=2 and not any(s in args for s in ('-h','--help')):
        force='--archive' in args
        if force and '--plot-only' in args: raise ValueError('--plot-only cannot use --archive')
        if force: args.remove('--archive')
        if name=='mosaic' and '--local' in args: args[args.index('--local')]='--l2'
        manual=any(x.split('=')[0] in ('--local','--l2','--mast') for x in args)
        if force and manual: raise ValueError('Cannot mix --archive and explicit inputs')
        if force: os.environ['ROMAN_ARCHIVE_ONLY']='1'
        if '--plan' in args and name in ('preview','mosaic'):
            if '--l2' in args: args[args.index('--l2')]='--local'
            args=[s for s in args if s!='--no-l3']
            name='l2'
    return subprocess.call([sys.executable,'-B',str(ROOT/TOOLS[name]),*args])


if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,OSError) as e: sys.exit(str(e))