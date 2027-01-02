#!/usr/bin/env python3
"""Coordinate-first Roman WFI tools."""
import argparse, os, sys, subprocess
from pathlib import Path
import roman_coord as coord

ROOT = Path(__file__).resolve().parent
TOOLS = dict(qa='phot_qa.py', archive='roman_archive.py', phot='roman_phot.py', l2='roman_l2.py', preview='wfi_mosaic.py', core='official_core.py',
             mosaic='wfi_stage1.py', review='review_mosaic.py', test='test_rwfi_offline.py')


EXTENSIONS = 'gaia catalog detector cutout psf forced target vet inject viewer timing difference rapid sed planning spectra shape'.split()
TOOLS.update(daily='roman_daily.py', summary='roman_summary.py', run='roman_project.py', match='phot_audit.py', doctor='roman_doctor.py')
TOOLS.update({name:'roman_'+name+'.py' for name in EXTENSIONS})


QUICK = """Roman WFI | 常用命令（在项目目录运行）
  python roman.py doctor --query                 查询软件与 CRDS
  python roman.py doctor --install corgidrp      直接安装到当前环境
  python roman.py doctor --update romancal       直接更新当前环境
  python roman.py archive -h                       归档与数据获取速查
  python roman.py archive --mounted --pid 1024     查询挂载文件（不查 MAST）
  python roman.py archive 2026-12-20                 按 UTC 查 WFI 归档（仅元数据）
  python roman.py summary F062 cal --verbose       查看本地文件
  python roman.py archive RA DEC --save archive.json  查询归档（联网）
  python roman.py archive archive.json 8 145       预览清单中的编号，不下载
  python roman.py difference A_cal.asdf B_cal.asdf  同滤光片全场差分
  python roman.py vet difference --top 10          复核前 10 名
  python roman.py target difference D00005 D00002  成像、光变与 SED
  python roman.py target RA DEC                    固定坐标测光，输出 target

简写默认读取 data/L2；差分输出 difference，复核和追踪输出 vet_目录名、target_目录名。
已有结果不会覆盖；用 --out 指定新目录。归档下载须明确指定 --download。
完整说明：python roman.py --help-all    参数：python roman.py 命令 --help"""


ARCHIVE_HELP = """Roman Archive | python roman.py archive ...

查观测（UTC）
  不带参数                       上一个完整 UTC 日
  2026-12-31 [结束日期]          按日查询，含首尾两天
  --pid 1024 --info              项目及观测统计；--list-pids 列出项目
  --mounted [--pid 1024]         列出挂载项目或文件；加 --info 读取 L2 时间

查产品（默认预览，不下载）
  RA DEC --save target.json      按坐标查询；也可用 --pid 1024 替代坐标
  --read Daily/2026-12-31 --exposure 1 2    离线查看；加 --save target.json 联网查产品
  target.json [1 2]              离线预览清单，可指定产品编号
  --date 起日 [止日]             筛选坐标查询或已有清单，含止日
  --level 2 4  --kind cal cat  --filters F106  --detector WFI01  --visit 编号

取数据（需已有清单）
  target.json --kind cal --link            只建软链接，不回退下载
  target.json 1 2 --download                只下载列出的产品
  --manifest target.json --download --all   确认下载全部产品

--out 目录   --verbose 详细输出   --help-all 全部模式和高级选项
日期、挂载、产品选项分属不同模式。--save 保存所选曝光的全部产品清单，筛选条件在取数据时需重写。"""


def archive_help(args):
    """Handle help before routing: never send user-supplied actions to a backend."""
    if '--help-all' in args:
        print(ARCHIVE_HELP)
        for title, module in [('项目、坐标与清单', 'archive'), ('日期与历史', 'daily')]:
            print('\n=== ' + title + ' ===', flush=True)
            subprocess.run([sys.executable, '-B', str(ROOT/TOOLS[module]), '-h'], check=True)
        print('\n=== S3 挂载 ===', flush=True)
        from roman_mounted import main as mounted_query
        return mounted_query(['--mounted', '-h'])
    print(ARCHIVE_HELP)
    return 0


def compact(name, args):
    """Expand only new positional forms. Never infer a manifest or request a transfer."""
    import re
    if not args or args[0].startswith('-'):
        return args
    first, *rest = args
    opts = {x.split('=', 1)[0] for x in args if x.startswith('--')}
    if name == 'archive' and first.lower().endswith('.json'):
        ids = []
        while rest and not rest[0].startswith('-'):
            if not re.fullmatch('[1-9][0-9]*', rest[0]):
                raise ValueError('Expected positive IDs after the manifest')
            ids.append(rest.pop(0))
        if any('--ids'.startswith(x) or '--manifest'.startswith(x) or '--all'.startswith(x) for x in opts):
            raise ValueError('Do not mix compact and explicit manifest or ID selection')
        if not ids and any('--download'.startswith(x) for x in opts):
            raise ValueError('List IDs explicitly for downloads or use the full --manifest syntax')
        return ['--manifest',first] + (['--ids',*ids] if ids else []) + rest
    if name == 'summary':
        fields, kinds = [], []
        rest = args.copy()
        while rest and not rest[0].startswith('-'):
            item = rest.pop(0)
            (fields if item.upper() in coord.FILTERS else kinds).append(item)
        if (fields and opts.intersection({'--filters','--filter'})) or (kinds and '--kind' in opts):
            raise ValueError('Specify each filter or product selection only once')
        return (['--filters',*fields] if fields else []) + (['--kind',*kinds] if kinds else []) + rest
    if name == 'difference' and len(args) >= 2 and all(x.endswith('_cal.asdf') for x in args[:2]):
        return ['search','--pair',*args[:2],'--full-frame',*args[2:]] + ([] if '--out' in opts else ['--out','difference'])
    source_ids = bool(rest and re.fullmatch(r'D[0-9]+', rest[0]))
    if (name == 'target' and len(args) >= 2 and not source_ids
            and not opts.intersection({'--difference','--plot-only','--sources','--top'})):
        try:
            coord.validate(*map(coord.coordinate_float, args[:2]))
        except (ValueError, argparse.ArgumentTypeError):
            return args
        return args + ([] if '--local' in opts else ['--local','data/L2']) + ([] if '--out' in opts else ['--out','target'])
    if name in ('vet','target'):
        if name == 'target' and not (source_ids or '--top' in opts or '--sources' in opts):
            return args
        ids = []
        while rest and re.fullmatch('D[0-9]+',rest[0]):
            ids.append(rest.pop(0))
        if '--difference' in opts or (ids and opts.intersection({'--sources','--top'})):
            raise ValueError('Use a single difference directory and source list')
        if '--local' not in opts:
            rest += ['--local','data/L2']
        if '--out' not in opts:
            rest += ['--out',name+'_'+(Path(first).name or 'run')]
        return ['--difference',first] + (['--sources',*ids] if ids else []) + rest
    return args


def main():
    args=sys.argv[1:]
    if not args or args[0] in ('-h','--help'):
        print(QUICK)
        return 0
    # Keep the legacy daily dispatch private: its PID and manifest defaults differ.
    if args and args[0] in TOOLS:
        name=args.pop(0)
        if name=='archive' and ('--help-all' in args or args in (['-h'], ['--help'])):
            return archive_help(args)
        if name=='archive' and '--mounted' in args:
            from roman_mounted import main as mounted_query
            return mounted_query(args)
        if name=='archive':
            from roman_discovery import route
            name,args=route(args)
        args=compact(name,args)
    else:
        name='l2'
        if args[0]=='--help-all':
            print('''Roman WFI | Coordinate-based imaging tools

Usage:
  python roman.py [l2|preview|core|mosaic|phot|review] RA DEC [options]
  python roman.py archive RA DEC --save archive.json
  python roman.py archive archive.json --level 2 4
  python roman.py qa --run RUN --out NEW [--sources S0001 S0002]
  python roman.py test
  python roman.py STAGE --help

RA and DEC are ICRS decimal degrees (0 <= RA < 360, -90 <= DEC <= 90).
Choose one stage at a time. Omitting the stage runs l2, not the full pipeline.

Stages:
  run      Offline counterpart project: JSON recipe, photometry, matching and QA.
  summary  Local file counts and WFI exposure times by filter (default ./data).
  doctor   --query / --install NAME / --update [NAME]. Changes apply to the current environment.
  match    Compare L4 centroid and PSF matches to a dual run.
  archive  UTC yesterday (no args), date/range, --read DIR, --history, --future, coordinates, PID or --mounted; manifest --link --from DIR or --cloud.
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
  vet        Screen full-frame SFFT peaks and inspect selected local exposures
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