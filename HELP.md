# Roman WFI pipeline: command guide

Keep the Python files together. You can work in any directory. The examples use Bash or Zsh and assume an active Python environment with the Roman dependencies. Use `jwst_analysis` for local screening and previews on this workstation. For `core` or `mosaic`, switch to a compatible environment with `romancal` before running the command. All stages use the same interpreter as the launcher.

## Coordinates copied from a paper or catalog

RA and Dec use ICRS decimal degrees. Both `−27.542513` (Unicode minus, U+2212) and `-27.542513` (ASCII) mean the same southern declination. For a Nexus checkout in `~/myRomanPipeline`, list candidate products without starting reduction:

```bash
python ~/myRomanPipeline/roman.py 267.278701 −27.542513 --plan --archive
```

Archive discovery needs a working connection to MAST. To test the parser offline, run `python ~/myRomanPipeline/roman.py test`. For older mosaics, use the original script version for `--resume` and checksum-based review.

## Quick start: local data

Run these commands in a new working directory. Change `DATA` to point to your own L2 files. The example coordinates are not program defaults. Replace both values together when changing fields.

```bash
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
```

Use `--local ./input --out ./output` if you keep your data in the current project. Do not create the output directory in advance. For paths containing spaces, keep the double quotes. `--input` and `--output` are not option names.

## Choose a task

| Command | What to inspect |
|---|---|
| `python "$R" -h` | All stages and common options |
| `python "$R" test` | Offline regression tests; no data required |
| `python "$R" 177.00003001549 -62.20691022592 --plan` | Filter and input file names. Local matches are not a complete archive census. |
| `python "$R" 177.00003001549 -62.20691022592` | Run L2 screening only. Check each `status` and `reason` in `frames.csv`. |
| `python "$R" core 177.00003001549 -62.20691022592 --local "$DATA" --filters F158 --out ./resampled` | ResampleStep only. Check FITS image, WEIGHT and NEXP. |
| `python "$R" mosaic 177.00003001549 -62.20691022592 --local "$DATA" --filters F158 --check` | Test the grid without running Drizzle. |

### Archive discovery

```bash
python "$R" 315.89876969225 45.75153283211 --archive --plan
```

This contacts MAST for metadata. A timeout or a partial response is not evidence of zero coverage. Remote processing requires `MastMissions.get_product`. Without `--local`, automatic discovery searches `*/L2`, `*/data/L2` and `*/rgb_data` below the script directory's parent, then tries the archive if no files match. Use `export ROMAN_DATA="$DATA"` to restrict discovery to a local tree; `unset ROMAN_DATA` restores automatic selection.

### Compare with local L3 coadds

```bash
python "$R" mosaic 177.00003001549 -62.20691022592 --local "$DATA" --l3 ./L3 --filters F158 --out ./comparison
python "$R" review 177.00003001549 -62.20691022592 --out ./comparison
```

Supply a real L3 directory containing matching `*_coadd.asdf` files. Check `summary.json` for skipped bands and errors. A comparison measures image morphology, not absolute flux agreement. Preview maps use binning, not Drizzle. `HOLD` means no reported photometry. `target_nexp = 0` means no valid contribution at that pixel, not zero flux.

### Resume or inspect a previous mosaic

```bash
python "$R" mosaic 177.00003001549 -62.20691022592 --local "$DATA" --filters F158 --scale 0.5 --no-l3 --out ./mosaic --resume
```

Keep the same coordinates, scale, inputs, L3 settings, romancal version and script bytes. Even a help-only change alters the script hash. For an older run, use its original code for `--resume`, or start a new output directory. For metadata review only, pass `--script /path/to/original/wfi_stage1.py` to `review`. Do not edit the recorded hash. The review checks metadata, not photometric accuracy.

For individual arguments, run `python "$R" STAGE --help` with `l2`, `preview`, `core`, `mosaic` or `review` in place of `STAGE`.
