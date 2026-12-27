# Counterpart workflow for a local Roman WFI project

Start from trusted local imaging L2 files and corresponding exposure-level L4 Parquet catalogs. Do not download implicitly. Run `python "$R" doctor` to list distribution versions; this is not an import test. A recipe is JSON, not a shell script. Paths are relative to its directory; `~` works. Change the example coordinates and folders before running.

```json
{"task":"counterpart", "ra":100.0, "dec":-20.0, "radius":3,
 "local":"L2", "l4":"L4", "filters":["F158"], "out":"runs/first"}
```

```bash
R="$HOME/myRomanPipeline/roman.py"
python -B "$R" run project.json --plan
python -B "$R" run project.json
```

`--plan` checks recipe keys and directories, not coverage. Use a fresh output outside inputs. Omit filters for all local WFI bands. Radius is in arcsec. `run` orchestrates `phot --method dual --official archive`, `match`, then `qa`. This is not L1 calibration or L3 production. No remote source discovery or fallback to a new official fit. Supply an empty local L4 folder if intentionally checking missing references. Do not confuse missing catalog, no counterpart and zero flux.

To audit a previously completed dual/archive fit without refitting, replace the recipe (retain the original L4 tree):

```json
{"task":"counterpart", "cache":"runs/first/phot", "l4":"L4", "out":"runs/second"}
```

Optional: add `"competition":["C000001","C000002"]` using two real IDs from that same run. Other source amplitudes and background remain fixed. See [matching](MATCH.md). Only use trusted immutable caches. The QA strict table describes the original fit; match statistics describe the L4 files supplied now. Different L4 coverage or versions can change results. Never silently pool these samples.

## Contract for analysts and agents

1. Record version (`git rev-parse HEAD`), coordinate frame, position epoch, uncertainty and data authority. Confirm local inputs; never infer a counterpart from proximity alone. Generate a recipe with the smallest useful filter set, not a new processing program. Inspect the plan.
2. Run once. Read `workflow.json` even on nonzero exit. Exit 0 = COMPLETE processing, 2 = PARTIAL or HOLD when a report exists. A missing report, FAILED, interrupted RUNNING or parser error needs inspection of stderr and stage logs. Never delete a failed run to retry.
3. Use `candidates.csv` (distance-sorted, all fitted IDs), `qa/strict.csv`, `match/coverage.csv`, `match/sensitivity.csv`, `match/statistics.csv`, optional `match/competition.csv` and the original `phot/figures/` or cached atlas. Return counts for requested vs. available frames, unique objects vs. pairs, signed fluxes, uncertainty and diagnostic flags. Distinguish formal errors from systematic uncertainties. Fixed-input comparisons and a successful CLI are not scientific identification.
4. Review calibration advisories and [official known issues](https://roman-docs.stsci.edu/roman-news-hub/known-issues/known-issues-for-wfi-exposure-level-data-products). No time-dependent flux correction is applied automatically. A matched catalog position need not be a PSF coordinate.

Other workflows: [batch simulation diagnostics](BATCH.md) and [Gaia](GAIA.md). Offline stage commands run in separate processes. A reviewed recipe does not grant permission for downloads, environment changes or publication.
