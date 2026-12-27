# Gaia reference workflow for Roman WFI

Use an absolute path to `roman.py` from any science directory. All commands are offline by default. A release label is not an epoch. Only `versions --online` checks live ESA TAP metadata; no sky target is sent by that command. It checks the DR3 and DR4 main tables and required columns, not ESA announcements or future data releases. HTTP failures are not evidence a table does not exist. The highest verified supported release is reported as `latest`. Offline, latest means highest supported cached release (for a query, one with sufficient coverage). Name a release explicitly for a controlled comparison. No automatic update job runs.

```sh
R="$HOME/myRomanPipeline/roman.py"
G="$HOME/work/RomanReference/Gaia"
I="$PWD/exposure_cal.asdf"
RAW="$PWD/exposure_uncal.asdf"
python "$R" gaia versions --cache "$G" --offline
python "$R" gaia versions --cache "$G" --online
# This next command can transfer catalog data. Use only after checking quota.
python "$R" gaia query --image "$I" --cache "$G" --release dr4 --online --out refs4
# Read a cached cone; repeat with --pin SHA256 to lock one specific snapshot.
python "$R" gaia prepare --image "$I" --cache "$G" --release dr4 --offline --out replay4
# Only for a deliberate refresh of this field (not an incremental all-sky sync):
# python "$R" gaia update --image "$I" --cache "$G" --release dr4 --online --out updated4
```

Supply an existing WFI L2 image for pointing, WCS extent and exposure start. The core L2 is suitable; an archive image may also supply the geometric footprint. Cone radius samples the WCS perimeter, plus `--margin` (120 arcsec default; not completeness for arbitrary motion). Selection uses the full detector rectangle after propagation, not its DQ mask. A verified larger cone can serve a smaller one. `--limit` defaults to 100000 rows, responses are capped at 256 MiB; overflow is rejected, not cached as complete. Reduce the requested area where appropriate or raise the row cap deliberately. The service can impose a lower cap. Do not sum or splice partial results. Snapshots are raw selected columns in `CACHE/gaia_store/RELEASE/SHA256.ecsv`; keep the SHA256 from `gaia.json` independently. Changing releases never overwrites a snapshot. A pin is replay-only. Use separate trusted cache and output directories. A corrupt snapshot cannot be reused. Metadata queries can succeed while science queries fail.

`query`, `prepare` and `update` all write new directories: `propagated.ecsv` (in frame), `reference.ecsv` (fit only), `holdout.ecsv` (withheld), `gaia.json` (selection and provenance). READY requires ten distinct candidates, not ten matched stars. An inadequate sample is HOLD. Stars lacking proper motion are not assumed stationary. Positions use each source's TCB Julian `ref_epoch`, the Gaia eastward PM convention and a rectilinear displacement, optionally using positive parallaxes and radial velocities. Earth's barycentric position approximates the observer, **not** a Roman spacecraft ephemeris. `--no-parallax` is proper-motion only. Only RA and DEC are updated, in degrees; ref_epoch and other raw columns still describe the input solution. The sky split hashes 30 arcsec coordinate cells with a default nominal fraction 0.2 (`--holdout 0` uses all sources, disabling validation). Small fields can have no withheld stars. Check the actual sample counts.

Optional filters: `--max-ruwe` and `--clean`. DR3 clean requires clear duplicated_source and non_single_star. DR4 clean requires clear blended and unreliable_astrometry and the exact astrometry_origin tag all_source_astrometry. These are conservative project rules, not a universal single-star definition. Confirm the field semantics and counts for your release before adopting them. Missing requested fields fail, unknown flags are rejected. Without cuts this is an engineering baseline. Proper motion, quality and crowding selection can alter the reference population. Verify selection with held-out stars and an independent catalog when available.

## Explicit RomanCal/STCAL Gaia DR3 S3 route

ESA TAP is still the default. No automatic backend or release switch occurs.

```sh
# Local capability only. This does not probe S3 or ESA.
python "$R" gaia versions --backend s3 --cache "$G"
# Authorizes a real anonymous S3 cone read when no covering snapshot exists.
python "$R" gaia query --backend s3 --release dr3 --online --cache "$G" --image "$I" --out refs_s3
PIN=$(python -c 'import json;print(json.load(open("refs_s3/gaia.json"))["snapshot"]["sha256"])')
python "$R" gaia prepare --backend s3 --release dr3 --offline --cache "$G" --image "$I" --pin "${PIN:?}" --out replay_s3
python "$R" detector calibrate "$RAW" --l2 "$I" --full --cache "$HOME/crds_cache" --context roman_0104.pmap \
    --gaia-backend s3 --gaia-release dr3 --gaia-cache "$G" --gaia-pin "${PIN:?}" --out full_s3
python "$R" gaia evaluate --run full_s3 --out residuals_s3
```

`--backend s3` uses STCAL get_catalog with GAIADR3_S3, not TAP. `--release dr3` is mandatory for query/update/prepare. STCAL reads HATS partitions via PyArrow. Actual bytes read may exceed the returned table size. `--limit` applies **after** the read, not as a network budget. No row truncation is accepted. `update` explicitly refreshes a cone. No automatic download inside `detector calibrate`.

Snapshots under `gaia_store/GAIADR3_S3` contain unpropagated rows (epoch=None). At preparation, STCAL's own `_correct_for_proper_motion` is applied once to a masked copy at exposure start in decimal years. This private adapter was tested against STCAL 1.21.0; missing support fails closed. `ref_epoch` stays the raw catalog epoch; use `target_decimalyear` for output positions. Earth is not a Roman ephemeris. Invalid PM/parallax rows are dropped. Missing integer identifiers, duplicate identifiers or unsupported quality overrides stop the run. Do not use `--clean`, `--max-ruwe` or `--no-parallax` with S3. The query footprint, filtering and held-out subset can differ from unmodified RomanCal; test fitting and sky residuals independently.

## Offline calibration and evaluation

```sh
# Set PIN4 to the raw snapshot.sha256 from refs4/gaia.json.
python "$R" detector calibrate "$RAW" --l2 "$I" --full \
  --cache "$HOME/crds_cache" --context roman_0104.pmap \
  --gaia-cache "$G" --gaia-release dr4 --gaia-pin "${PIN4:?set PIN4}" --out full4
python "$R" gaia evaluate --run full4 --out residuals4
# Repeat query and calibration for DR3 with its own pin and full3 directory.
python "$R" gaia compare --run full3 --other full4 --out comparison
python "$R" detector compare "$I" full4/local_cal.asdf --out archive_vs_full4.json
```

Use the actual historical pmap, not necessarily the example. The Gaia flags require `--full --l2` and a cache; there is no network fallback inside calibration. Calibration regenerates references from the raw snapshot, so repeat matching `--gaia-clean`, `--gaia-max-ruwe` and `--gaia-holdout` where used. To preserve nondefault preparation exactly, use `--abs-refcat refs4/reference.ecsv` instead of the Gaia flags; generic reference runs do not certify a holdout. Tables should contain unmasked numeric RA/DEC degrees at exposure epoch, or compatible sky_centroid, at least ten unique positions. External files without epoch metadata require manual verification. The original core mode remains unchanged. `audit.json` records the selected table, fit metadata where available and product hashes. Inspect actual steps and counts, not merely RETURNED.

Validation requires successful Gaia-mode outputs, including the original audit, `gaia/`, ASDF and Parquet. It reprojects pixel detections, rejects non-mutual or ambiguous candidates and detections within the match radius of training references. Default radius 0.3 arcsec; change with `--radius`. Ten matches is an engineering reporting floor, **not** a precision threshold. Compare only uniquely paired detections within `--pair-pixel` (0.05 by default) on the same exposure. Inspect `validation.json` and the ECSV residuals, including sample sizes. Residuals are conditional on selection and truncated by the matching radius. The releases are correlated, the split is per release, and residuals against their own held-out stars are not external absolute accuracy. Detector comparison separately measures archive agreement. This is an ESA TAP path using official RomanCal fitting, not a claim of bitwise equivalence to the native STCAL Gaia S3 selection.

Run all tests with `python -B -m unittest discover -s /path/to/myRomanPipeline -v`. The short `roman.py test` command only runs the original offline suite. Optional dependencies include Astropy, requests, scipy, roman_datamodels, pyarrow and RomanCal. No reference products are bundled.
## Audit trails

`gaia evaluate` now adds `left_holdout.ecsv` with every held-out ID, nearest surviving separation and assignment reason. `compare` also writes `right_holdout.ecsv`. No neighbor means none after pixel, WCS and training-neighborhood exclusions, not a non-detection. `diagnostics` separates detector y below 256 from the rest and, where possible, G below 20 from fainter stars; these exploratory cuts are not significance tests. TAP metadata probes retry transient HTTP errors at most twice and stop probing a busy shared endpoint. Science transfers are not retried. `latest_cached` is not the latest online release.
