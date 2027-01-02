# myRomanPipeline

**Development branch `v0.9-daily`** · [`roman.py archive` · UTC reports and Nexus checks](DAILY.md). Run `python -B daily_check.py` offline first. Live archive and schedule validation is pending.

[Development roadmap and branch guide](ROADMAP.md) · [Requirements register](BACKLOG.csv)

A research CLI for Roman WFI data. Keep the checkout together and run `roman.py` from the directory where you want to work. This project wraps official tools and provides separate diagnostics; it is not an official mission pipeline.

## One project, one entry point

### Doctor：查询、安装、更新

```bash
conda activate roman_analysis
R=~/soft/myRomanPipeline/roman.py
python "$R" doctor --query
python "$R" doctor --install corgidrp
python "$R" doctor --update romancal
```

**安装、更新直接写当前环境，不是预览。** 只想查看版本请用 `--query`。可用空格分隔包名。`--install` 跳过已安装包。`--update` 默认检查所有已安装的受管包，按正式 wheel 从高到低查找兼容版本；找不到则保留原版本，继续更新其他可兼容包。关联包联合检查，不自动更换未选中的依赖。软件包 `crds` 与定标映射分开，不自动更换映射或下载科学产品。网络或安装异常不是依赖冲突；实际写入失败立即停止，请检查日志与安装前快照。

See [WORKFLOW.md](WORKFLOW.md) for `roman.py run project.json --plan`, local L2 + L4 analysis, or reusing a dual cache. Read `workflow.json` for partial coverage. See [MATCH.md](MATCH.md) for coordinate sensitivity and [BATCH.md](BATCH.md) for multi-source recovery.

## Start on Roman Nexus

In a terminal with the Roman science environment active, clone once or fast-forward a clean existing checkout. Use an absolute path for the entry point.

```bash
R="$HOME/myRomanPipeline/roman.py"
python -B "$R" -h
python -B "$R" gaia versions --backend s3 --cache "$HOME/work/RomanReference/Gaia"
python -B "$R" planning check -h
```

The S3 capability check is local. A real cone query needs explicit network access. See [Gaia](GAIA.md) for the DR3 S3 route, snapshot pinning and offline calibration. Do not substitute another release when a service is unavailable.

## Reuse a completed full Gaia run

Calibration, archive comparison and held-out astrometry are separate commands. Set `RUN` to the full output directory, not its `gaia` subdirectory. The evaluator needs the original audit, image, Parquet catalog and Gaia products. No new science download or L1 processing is required.

```bash
(
  set -eu
  R="$HOME/myRomanPipeline/roman.py"
  : "${RUN:?Set RUN to the absolute full calibration directory}"
  test -s "$RUN/audit.json"
  work=$(mktemp -d "$RUN/check.XXXXXXXX")
  printf 'Results: %s/validation\n' "$work"
  python -B "$R" gaia evaluate --run "$RUN" --radius 0.3 --out "$work/validation" || {
    echo 'Check diagnostics or errors before retrying.' >&2; exit 1;
  }
  ls -lh "$work/validation/validation.json" "$work/validation/left.ecsv"
)
```

Do not pre-create the output subdirectory. `DIAGNOSTIC` does not certify absolute accuracy. Report the matched fraction, radius, signed offsets and residual distribution, including tails. Compare archive WCS agreement separately from same-release holdout residuals.

## Guides

- [Commands and examples](HELP.md) · [Detector calibration](DETECTOR.md) · [RomanISim](SIMULATION.md)
- [Imaging](IMAGING.md) · [Photometry](STARS.md) · [Field analysis](FIELD.md) · [Extensions](EXTENSIONS.md)

For controlled simulation studies, keep the input catalog, seed, reference context and exposure settings with each run. Compare isolated stars before testing blends. Finite-aperture recovery is not a total flux calibration.

Run `python -B -m unittest discover -s "$(dirname "$R")" -v` for full test discovery. Some tests require optional science packages; inspect skips.