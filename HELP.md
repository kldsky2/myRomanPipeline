## Everyday CLI

`python roman.py archive -h` shows frequent tasks. `python roman.py archive --help-all` shows project/product, UTC and mounted modes separately. No query runs for help. `archive target.json 1 2` previews IDs offline. `archive --read Daily/2026-12-31 --exposure 1 2 --save target.json` requests online product metadata; omit `--save` for offline display. Old explicit preview and byte-format switches remain accepted for existing scripts. Dates are inclusive UTC days; use `--date` after coordinates or the inventory name. A manifest may contain more products than the current preview. Always repeat filters when requesting files.

### Mounted discovery (no MAST or product reads)

```bash
python roman.py archive --mounted
python roman.py archive --mounted --pid 1054 1098 --level 2 4 --kind cal cat segm --out MountedReport
python roman.py archive --mounted --pid 1098 --filters F129 --detector WFI01 --verbose
```

The first command lists PID directories only. Supply `--from DIR` to replace `/s3/stpubdata/roman/public` with a trusted directory containing numeric PID directories. The query lists regular files immediately under L1–L4, never follows child links and never creates links. A listing may cause object-store metadata requests. Missing directories are reported separately from no matches. A missing requested PID or an incomplete scan returns nonzero. `--out` must be new and outside the public tree; files.csv contains paths and programs.csv contains counts, not a transfer manifest. Exposure counts use detector filenames only, not tiles; file dates are not observation dates. Use MAST separately for sky positions and archive coverage.

### Mounted L2 timing (optional metadata reads)

```bash
python roman.py archive --mounted --info --pid 1024 --verbose --out Times1024
python roman.py archive --mounted --info --out MountedTimes
```

Without `--pid`, **all visible numeric PIDs** are scanned. Only L2 imaging `_cal.asdf` files are timed. Visit, filter and detector selections apply before grouping. This reads mounted ASDF metadata through roman_datamodels (S3 traffic; no full-file copies or MAST calls). One successful detector per exposure and band supplies the start UTC and effective seconds; failures prompt another detector. No cross-detector timing validation. File modification UTC covers all matching regular files, not just representatives. It is not a release date. Age is elapsed days since the latest observed start, not synchronization delay. A newer observation does not imply complete earlier coverage.

Each scan re-lists files. Successful representative times persist in `~/.cache/myRomanPipeline/mounted-time-v1.sqlite` keyed by absolute path, byte size and modification time. A replacement preserving all three is not detected. No ASDF arrays are stored. A fresh `--out` directory saves summary.csv, programs.csv, exposures.csv, files.csv and issues.csv. PARTIAL includes missing PID/L2, unreadable files and fallback errors. NO_MATCH is distinct from a missing directory. Partial or entirely untimed queries exit nonzero. Compare PID 1024 against `summary --local /s3/stpubdata/roman/public/1024/L2 --kind cal`; recheck cache hits on repeat.

### Unified archive and mounted inputs

```bash
python roman.py archive 2026-12-20 --source caom --out Daily_test
python roman.py archive --read Daily_test --verbose
python roman.py archive --read PATH_TO_ONE_DATE --exposure 1 3 --save selected.json
python roman.py archive selected.json --level 2 --kind cal --link --from /path/to/shared/data --out data
python roman.py summary --local data --verbose
python roman.py archive --read Daily_test --access-index data/data_access.json
```

`python roman.py archive` (also with `--verbose` alone) queries the last completed UTC day. Put a UTC date or range first for dated reports, including offline reports from `archive YYYY-MM-DD --manifest target.json`. Without a date, `archive --manifest target.json` previews products and `archive --pid PID` queries the project. Date/PID display filtering does not narrow the live day search. For coordinate or manifest selections use `--date YYYY-MM-DD [YYYY-MM-DD]` after coordinates or the manifest. Dates include the final UTC day. Product ID numbers refer only to the saved manifest; exposure numbers refer to the original day CSV. `--read` alone is offline; adding `--save NEW.json` explicitly requests **online metadata** for selected exposures in exactly one date folder. The new manifest contains all returned products for those exposures. Repeat level/kind filters for access. No transfer is implicit.

`--link` checks the destination, then ordered `--from` directories (or colon-separated `ROMAN_LINK_ROOT`). With neither override, `--link` and `--access auto` check `/s3/stpubdata/roman/public` and probe exact `<numeric PID>/L<level>/<filename>` paths only. Mounted products include standard filter-tagged L2 cal/wcs/preview/thumb, L3 coadd/asn/preview/thumb and L4 cat/segm when listed in the manifest. No L1 path is inferred. For a separate existing L1 folder pass `--from` explicitly. Use a trusted mount, data root, level directory or flat directory. Checks standard L-level/filter and supported public bucket layouts, not arbitrary recursive paths. Checks full filename and known byte count plus SHA256 when supplied. Size alone is not content verification. No overwrites or fallback downloads. `--repair` replaces only managed, unchanged broken links with verified replacements. Treat shared inputs as read-only: symlinks do not enforce filesystem permissions. Keep outputs separate. `data_access.json` records local paths; do not publish it. `summary` reads linked L2 metadata; CLOUD entries are unprobed references only. `--access-index` displays last saved state per dataset, not live availability.

`--access auto` reuses files, then links, then records supported cloud references. `--cloud` skips source lookup. Only public, recognized L2 cal and L3 coadd ASDF paths with known sizes are candidates; object availability is not guaranteed. `archive selected.json 1 --cloud --cloud-meta` explicitly probes the ASDF top-level keys via S3 range reads for that product ID (requires boto3, fsspec and asdf). No disk staging. Use only trusted self-contained ASDF. Science tools expecting paths require actual files or mounted links, not cloud JSON. Never pass a cloud reference as a local file. `--download` remains an independent, explicit action.

`python roman.py archive --read Daily_test --verbose` reads saved reports offline and writes Explorer.html. Use `--pid 1054` or `--exposure 1` for detail.

[Daily UTC metadata, sky maps, history and separate schedules](DAILY.md): `python roman.py archive YYYY-MM-DD` (online), or add `--manifest archive.json` for offline partial coverage.

Run in the project folder. `roman.py -h` is the short guide; `roman.py --help-all` retains the complete overview. Named options remain available.

```sh
R=~/soft/myRomanPipeline/roman.py
python "$R" summary F062 cal --verbose
python "$R" archive target.json 13 150
python "$R" difference A_cal.asdf B_cal.asdf
python "$R" vet difference --top 10
python "$R" target difference D00005 D00002
python "$R" target 180.0 -30.0
```

Use IDs from that exact manifest or difference run. Archive defaults to local preview; compact transfers require positional IDs and explicit `--download`. Supply actual same-band cal paths in A/B order. Default new outputs: `difference`, `vet_<run>`, `target_<run>`, or `target` for coordinates. Override with `--out`. Follow-up uses `data/L2` unless `--local` is given; L4 overlays remain opt-in. For a centered difference use `difference search RA DEC --pair A B --out NEW`.

See [Extensions and additional examples](EXTENSIONS.md) for batch archives, detector diagnostics, cutouts, field tools, PSF training audits, forced photometry, time series, SEDs, planning and simulations.

# Roman WFI pipeline: command guide

[SFFT search and peak atlas](DIA.md) — `python roman.py difference atlas -h` for saved detections or `python roman.py difference search -h` for a new pair. A static counterpart is not required. The lower-level `build` and `detect` stages remain available.

For a blind search of two local, same-filter exposures, omit both coordinates and use a new output directory:

```sh
python roman.py difference search --full-frame --pair A_cal.asdf B_cal.asdf --out difference_full
```

Only the common, usable sky is searchable. Inspect tile failures and masks before interpreting a blank area. Reverse subtraction is a consistency check, not another epoch. See [DIA](DIA.md) for the approximate PSF and score definitions.

[RAPID difference products and alerts](RAPID.md) — `python roman.py rapid -h`.

[Offline project recipes and status codes](WORKFLOW.md) | [PSF/centroid matching](MATCH.md) | [Simulation batches](BATCH.md)

Keep the Python files together. You can work in any directory. The examples use Bash or Zsh and assume an active Python environment with the Roman dependencies. Use `jwst_analysis` for local screening and previews on this workstation. For `core` or `mosaic`, switch to a compatible environment with `romancal` before running the command. All stages use the same interpreter as the launcher.

## Offline photometry QA (optional)

```bash
python roman.py qa --run RUN --out NEW --sources S0001 S0002
python roman.py qa --run RUN --out OTHER --sources C000001 --mosaic local.fits --size 51 --stpsf local_psf.fits --stpsf-ext DET_SAMP
```

Use a COMPLETE or PARTIAL dual, all or crowdscope run, a new destination outside RUN and local files only. No discovery, downloads, L2 fallback, PSF generation, new matching or fitting. Requires NumPy, pandas, Matplotlib, Astropy and Photutils with `profiles.RadialProfile` and `CurveOfGrowth`. The run must contain native obs/model/err/valid/core and the 4x empirical PSF. Missing dependencies or arrays are errors, not invitations to synthesize data. Treat a directory without the final `qa.json` as incomplete; retry in another new directory. The existing science fingerprint covers the standard science files, not summary, availability or optional FITS. Without a stored hash the check only detects changes during QA.

- Each QA plot is exported as a vector PDF and a 300 dpi PNG. Image limits are per exposure, not shared across frames. The valid core is the field selection, not an individual stellar core.
- `selected.csv`: full-catalog ranks resolved before selection. Default all. Selection limits strict comparisons and sky cutouts, not exposure diagnostics or full quality counts.
- `frame*_native.png`: zero-based cache pixels, background removed, shared data/model stretch, symmetric residual and residual/native ERR. Blank outside valid AND core or for nonfinite values or nonpositive ERR. ERR is not a fitted residual uncertainty. Saturation cannot be inferred. See `qa.json` for exposure keys and usable counts.
- `frame*_psf.csv/.png`: geometric center, annular means on the input scale and circular sums at the outer edges. EE divides by the last finite aperture sum (5 detector pixels for the empirical stamp). Never an infinite-aperture correction. Optional `stpsf.csv/.png` uses a user-supplied STPSF DET_SAMP or DET_DIST plane independently, in its own detector pixels and finite radius. Verify provenance, sampling, filter, field and normalization before comparison. No matching, rescaling or substitute PSF.
- `quality_full.csv` counts all cached comparison rows by branch, band, status, class and strict flag, including unmatched and unavailable rows. Dual uses per-exposure availability and origin, not a pooled reference. `strict.csv` and branch-specific ratio plots use cached strict mutual pairs only, CrowdScope/reference versus reference flux and reference S/N with bands distinguished. No graph for an empty branch. CrowdScope alone has no reference comparison.
- `S*_sky.png`: native celestial WCSAxes on the mosaic SCI or primary plane, BUNIT or explicit unknown, cyan catalog position, NaN edge padding. Size is in native pixels. No reprojection; unsupported lookup distortions, no overlap or no finite pixels fail the request.

Run `python test_phot_qa.py` separately from the legacy test suite. Test fixtures are engineering checks only.

## Fixed-position follow-up of difference candidates

Use `python roman.py target --plot-only RUN --l4 ./data/L4 --out NEW` to compare clean and cyan-marked grids via NEW/index.html without reading exposures or recomputing photometry. Omit `--l4` for plain grids. During a new target run `--l4 DIR` adds the optional viewer under OUT/L4. L4: 0 means no local catalog centroid in this stamp; No L4 means no matching exposure catalog. Mean panels overlay contributing catalogs, not a new stack detection. See L4_entries.csv for individual rows.

```sh
python ~/soft/myRomanPipeline/roman.py target --difference ./difference_full_F062 --sources D00001 D00002 --local ./data/L2 --out ./follow_up
python ~/soft/myRomanPipeline/roman.py target --difference ./difference_full_F062 --top 5 --local ./data/L2 --filters F062 F158 --out ./first_five
python ~/soft/myRomanPipeline/roman.py target 30 -20 --local ./data/L2 --out ./one_position
```

Choose a new output folder. IDs belong to one Rank.csv only. Top follows its original order (which can be distance, not strength). Filters select follow-up exposures, not discovery peaks. Open index.html, Candidates.pdf and BandStats.csv; use Candidates.csv and run.json for provenance. Photometry.csv keeps failures. The 3-pixel aperture uses an 8–12 pixel annulus. Images.pdf shows filters by row, MJD-ordered frames with upper-right WFI labels across and a finite-pixel mean at right. The display mean includes flagged stamps and is not used for flux. Lightcurve.pdf and SED.pdf are separate; empty panels report usable counts. Only PASS rows with finite errors >0 and valid times enter light curves and band estimates. Missing is not zero. MJD is UTC exposure start. Inspect the original discovery atlas for dipoles; Difference.pdf, when pair metadata exist, compares the original exposures by unique basename and repeats the discovery scores, not a new subtraction. Ensure the same exposure files are being used. The PSF option accepts a shared detector template; only use for compatible frames. Separate PSF plots require OK template fits. Neither estimate corrects to total flux or deblends stars. Formal errors ignore systematics. No automatic counterpart, periodicity, calibrated limit or simultaneous SED is inferred.

## Offline local summary

```sh
python ~/soft/myRomanPipeline/roman.py summary --verbose --kind cal --filters F158
python ~/soft/myRomanPipeline/roman.py summary --verbose --kind cal coadd cat --filters F062 F158
```

Both selectors are optional and case-insensitive. Multiple values within one option are alternatives; kind and filter must both match when specified. Filter selection uses the filename tag, not a directory label. Omit `--filters` to retain products without a known filter. Non-cal products have paths but do not contribute to L2 timing.

Run `python ~/soft/myRomanPipeline/roman.py summary` from the directory containing `data/`. Use `--local PATH` for another data root, `--verbose` for absolute product paths with filter and kind plus per-exposure UTC and MJD, or `--at RA DEC` for L2 WCS footprint selection (not DQ or source detection). Optional `--out NEW` outside the input tree writes `index.html`, `filters.csv`, `exposures.csv`, `files.csv` and `summary.json`. No archive or calibration calls.

The terminal always prints the same overview, including when --out is used. Product totals cover ASDF, Parquet and FITS files; lock and transfer state files are listed separately in files.csv. Hidden files and symlinks are skipped. L2 level matching is case-insensitive. Only standard WFI imaging L2 cal ASDF contributes exposure timing. Group by exposure ID and filter across detector files and copies; reject inconsistent timing beyond 1 ms. First and last are exposure starts; span and adjacent same-filter gap are start-to-start seconds. Total is summed effective duration, not wall time or usable integration at every position. `PARTIAL` exits 1 after reporting errors, skips and conflicts. `NO_L2` means no qualifying local exposures, not a non-detection.

## Public archive inventory and opt-in transfers

### Search by program (no sky position required)

```sh
conda activate roman_analysis
# Quick guide from two official pages, without scanning MAST:
python ~/soft/myRomanPipeline/roman.py archive --list-pids --guide-only --out ./guide
python ~/soft/myRomanPipeline/roman.py archive --list-pids --guide-only --keyword microlensing --out ./lensing
# One PID: observation metadata plus descriptions if published:
python ~/soft/myRomanPipeline/roman.py archive --pid 1043 --info --out ./p1043
# Potentially expensive: all matching WFI and CAOM metadata, no product downloads:
python ~/soft/myRomanPipeline/roman.py archive --list-pids --min-epochs 3 --out ./revisits
# Inventory, then preview from the same frozen inventory:
python ~/soft/myRomanPipeline/roman.py archive --pid 1043 1087 --save kepler.json --level 2 --kind cal --out ./data
python ~/soft/myRomanPipeline/roman.py archive --manifest kepler.json --pid 1043 --filters F062 --level 2 --kind cal --out ./data
# PID inventory: four concurrent product batches by default, no file transfer:
python roman.py archive --pid 1043 --level 2 --kind cal --save PID1043.json --out ./data
# Review the frozen file inventory by PID without network calls:
python ~/soft/myRomanPipeline/roman.py archive --manifest kepler.json --list-pids --out ./frozen
```

Live PID inventories use `--source both` by default (CAOM then WFI). For example, `python roman.py archive --pid 1043 --source wfi --save wfi-only.json` queries only WFI parents; `--source caom` queries only CAOM parents. Both still use the shared product-list service. Single-index success means complete within that index only, not a combined PID census. No silent fallback. JSON records `source`, `scope`, actual endpoints, source statistics and requests. Omit `--source` for coordinates, batch, reports, manifest replay and transfers; even explicit `both` is rejected there. WFI mismatches identify failed fields in the gaps without printing server messages or echoed values.

Products are listed in sorted batches of 20 (`--workers 1` for serial, default 4, maximum 8). Index pages and product completions report progress on stderr; product waits refresh every two seconds. ETA is per stage, estimated from this run, excluding reused batches. Product-list connect/read timeouts retry the same request after 1 then 2 seconds (three attempts total, retained in `requests`). Exhaustion, other transport errors and HTTP failures become gaps without splitting; only explicit pagination overflow can split a batch.

With `--save PID1043.json`, rerun the same command after interruption. Keep `.PID1043.json.products/` (unchanged for both, including old checkpoints), `.PID1043.json.products.wfi/` or `.PID1043.json.products.caom/` beside the JSON destination, with only one writer. Every run rechecks the selected indices. Only checksummed successful batches matching the source, PID list, endpoints, full parent metadata and batch IDs are reused; their original request audit is marked `resumed`. This cannot detect product-only changes invisible to the indices: use a fresh save name for a fresh query. Gaps or missing PIDs produce a nonzero exit and separate `PID1043.partial-*.json` and CSVs; inspect gaps before interpreting counts. Complete inventory save removes only its own source’s checkpoints, not earlier partial reports. Existing outputs are never replaced. Replay offline with `python roman.py archive --manifest PID1043.json --level 2 --kind cal --out ./data`.

Add `--download` to the explicit `--manifest` preview command after checking counts, gaps, space and filters. Use `--all` exactly when all files in the manifest are selected. A full transfer from a PID inventory is refused if there are unresolved gaps or missing PIDs. File IDs belong to one snapshot. With coordinates or `--manifest`, `--pid` filters that selection, not the full program. PID-only `--save` freezes all returned public products before filters. Parent-linked products may include shared mosaics; the parent PID does not establish exclusive provenance.

Reports use new directories. `programs.csv` summarizes unique PIDs, `official.csv` preserves each activity and its source URL, `observations.csv` contains parent metadata and `programs.json` records source diagnostics. A report is not a transfer manifest. `--verbose` shows all matched programs. `--archive-only` omits descriptions. `--guide-only` combines the [commissioning guide](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets) and [IPAC Cycle 1](https://roman.ipac.caltech.edu/cycle1-approved-programs); the latter includes non-observing awards. Multi-PID commissioning descriptions are shared, not visit assignments. Only targeted `--info` fetches Cycle 1 abstracts. Keyword search matches available text, not unfetched abstracts. Unavailable fields remain blank. Indexed does not imply publicly downloadable. A nonzero status can indicate partial data; check gaps before interpreting absences. The two indices need not contain identical sets.

Repeated coverage is a conservative lower bound: group recognized WFI exposure IDs, test a fixed sky point near each footprint center (0.025-degree bins) inside every contributing footprint, then count separate visits at least 24 hours apart in the same imaging band. Dithers and detectors cannot multiply one visit. Off-center overlap may be missed. This is not a count of detections, usable pixels or RAPID products. Inventory byte counts and levels are available in offline reports on product manifests, not from a metadata census.


```bash
R=~/myRomanPipeline/roman.py
python "$R" archive 267.278701 -27.542513 --save archive.json
python "$R" archive --manifest archive.json --level 2 4 --kind cal cat --filters F158 F213 --out ./data
python "$R" archive --manifest archive.json --ids 1 3 --out ./data
# Only after inspecting the selection and disk budget:
python "$R" archive --manifest archive.json --level 2 4 --kind cal cat --filters F158 F213 --out ./data --download
```

Archive output defaults to a short summary (decimal KB, MB, GB, TB). CSV/JSON keep exact byte counts. Use `--verbose` for file IDs and individual rows. On interactive terminals downloads display the current pending file, file and total percentages, and rolling transfer speed. Total progress includes verified cached bytes; speed excludes them. Redirected output uses plain lines instead of cursor movement.

Coordinates query public metadata only. --save writes the full, unfiltered inventory, a CSV with stable file IDs, and a grouped _summary.csv. Use a fresh filename. --manifest reuses this JSON offline for plans. Filters are OR within a flag and AND across flags. Use numeric levels as listed, e.g. --level 3 --kind coadd. Check the actual archive categories: selecting a level alone can include auxiliary files. Gaps are not proof of no observations.

MAST is the primary resolver. On a connection reset, timeout, HTTP 408 or 5xx during URL resolution, supported PUBLIC WFI L2 cal ASDF, L3 visit coadd ASDF and L4 exposure or visit catalog Parquet names can use anonymous `stpubdata` S3. This needs a frozen manifest with an exact product URI and known size. The client requires one exact public key, matching length and version, then uses conditional Range requests with the same checkpoint. No fallback for authentication errors, rate limits, redirects, TLS/proxy errors, L1 or unknown products. A transfer error is not permission to switch objects. `--check-origin` also tests a conditional HEAD range on the fallback path; it never reads science payloads. This does not replace discovery or add token support.

Add `--keep-going` to `--download` to continue a batch after exhausted transient retries only. The command still exits nonzero and lists failed IDs. Permission, identity, integrity and disk errors remain fatal. Omit the flag to stop at the first failed file. Reuse the same manifest and output directory to resume.

Transfers require --manifest --download; also add --all only if deliberately transferring every entry. Transient connection failures, short streams and HTTP 408/429/5xx receive up to three retries (1, 2, 4 seconds). Check the reported failure stage before retrying manually. Repeat the identical command to resume verified partial files or skip verified completed files. Keep the associated checkpoint files; unverified existing files are protected. Use the same --out root (default ./data) for previews and transfers. Products are grouped under L<level>/<filter>/ or MULTI. Use --local ./data/L2 and --l4 ./data/L4 for photometry. No implicit transfer via archive plans; other stages can still fetch remote inputs.

## Ranked SEDs and light curves

Use a completed photometry run. These commands do not redetect sources. Each output must be a new directory outside the cache.

```bash
python "$R" sed --run ./photometry --top 10 --out ./SED10
python "$R" timing --run ./photometry --top 10 --out ./LC10
python "$R" sed --run ./official --sources R0001 R0003 --out ./selected_SED
python "$R" sed --run ./coadd --l4 ./data/L4 --top 10 --out ./coadd_SED
```

`--top` selects the nearest ranked positions, not the brightest. Alternatively give `--sources` in display order. R = RomanCal rerun, O = archive L4, S/C = CrowdScope. IDs are local to the run, not cross-catalog identities. Older exposure runs recover ranks from the recorded position and match radius; unified runs reuse the rank and membership tables. `--reference` selects a branch of a multi-reference fit. L3 ranks with only positions need the matching local L4 PSF flux and uncertainty in nJy; they are not independent-exposure timing inputs.

`SED_ranked.pdf` (six per page) and `Lightcurve_ranked.pdf` (one position per page) have PNG previews. Plots use microJy; CSV flux columns use nJy. Observed SED uses signed inverse-variance means, with formal errors, no simultaneous-coverage assumption. Missing/flagged measurements are not upper limits. Inspect `targets.csv`, `sed_wide.csv`, `exposures.csv`, `curves.csv`, `lightcurve_index.csv`; ambiguous official groups are not merged into usable measurements. The ranked light curves use exposure starts and a separate time origin per filter. Inspect the companion `timing.pdf` for auxiliary series. With archived strict pairs in figures/unified, the blue L4 overlay uses only those same-exposure matches; its sample may differ from the primary mean. A non-detection in a detection-selected catalog is not a zero-flux sample.

## Distance ranking

S0001 is the nearest CrowdScope candidate to the original ICRS center. Equal separations use the C ID as tie-breaker. Both identifiers are local to this fit. Source ranks are assigned before selection; rank in index.csv is the page order, rank_id is the global S ID. Unpaired official rows have no CrowdScope rank. Redraw writes rank_map.csv without modifying the original tables.

```bash
python "$R" phot 267.278701 -27.542513 --out ./phot_all --plot-only --sources S0001 S0002
python "$R" phot 267.278701 -27.542513 --out ./phot_all --plot-only --distance-min 0.2 --distance-max 1.0 --limit 100
```

Inclusive arcsec cuts apply to the source atlases before --limit (default 20); they do not change the search radius or field summaries. Do not combine cuts with explicit IDs. Use either S or C IDs in lists and alias files. Per-source directories retain C IDs.

## Plot named CrowdScope candidates

Use source_id from catalog.csv in the same run (crowdscope, dual or all). IDs are not stable across fits. No archive access or fitting in plot-only mode. Older caches may require the original local files. Do not edit the science tables.

```bash
R=~/myRomanPipeline/roman.py
python "$R" phot 267.278701 -27.542513 --out ./phot_all --plot-only --sources C000023 C000056
python "$R" phot 267.278701 -27.542513 --out ./phot_all --plot-only --source-file sources.csv
```

Use one ID per line in TXT, or CSV:

```csv
source_id,alias
C000023,A
C000056,B
```

Names are display labels (short ASCII, up to 20 characters), never paths. Explicit IDs override --limit in input order. Missing or duplicate IDs fail. New plots_* directories contain Selected.pdf, the ordered atlases and sources/ID/{Field,MultiBand,Exposure,SED,Lightcurve,PSF}.pdf plus Photometry.csv and SED.csv. Positions and ratio summaries retain full-field context. Native field cutout vs registered zoom; purple indicates invalid pixels. Exposure images include flagged frames; only OK CrowdScope rows contribute to means, one per exposure. SED uses inverse variance, finite-template fluxes, formal errors only; light curves use exposure start or explicitly labeled index for legacy caches. PSF displays strict reference pairs when available. In all mode the long CSV repeats each CrowdScope measurement across reference blocks; do not average duplicate rows.

`phot --max-iterations 8` raises the cap for outer CrowdScope detection/refinement rounds (3–12; default 5), not the linear CG solver. Early stopping is independent of residual grading. Compare the candidate list and per-frame `crowd_iterations.csv` across runs before interpreting an extended search.

## Pixel quality policies

`--dq-policy strict` is the default. Do not mix runs with different masks. Use a new output per policy; `--plot-only` cannot change the mask.

- `mosaic --dq-policy official` uses the RomanCal resampler `~DO_NOT_USE` bit rule, not a blanket DQ/DQ2 veto. Finite science, positive finite ERR and exposure-time weighting still apply. This does not reproduce the entire archive recipe. Strict mode excludes all nonzero DQ/DQ2.
- `phot --method crowdscope --dq-policy official` audits the DNU-clear candidate count but keeps strict precision vetoes. It does **not** run the official source catalog step. The fitted mask is identical to strict.
- `phot --method crowdscope --dq-policy adaptive` is an experimental sensitivity check. Only WARM alone with zero DQ2 gets a quarter of inverse-variance weight. This factor is not a calibrated correction. Saturated and DO_NOT_USE pixels stay excluded. PSF training and background estimation stay strict. See `summary.json` and `crowdscope/crowd_frames.csv` for per-exposure counts.

With `--diagnostics`, `figures/diagnostic_*` separates finite original SCI, DQ classes, full model including sky, masked residual and residual/ERR (not detection significance). Predictions on masked pixels are not observations. Older caches without SCI are labelled as masked. The per-frame residual scale is a robust scatter of normalized residuals inside radius + 0.65 arcsec, not a source significance. A value above 5 no longer rejects the entire batch. `(5,6]` is WARNING: inspect affected measurements before use. Up to 3 is GOOD and `(3,5]` ACCEPTABLE. `(6,10]` POOR and above 10 SEVERE are diagnostic only: exclude these rows from science summaries (`flag != OK`). These engineering grades are not a calibration. Joint positions were fitted before grading; excluding a measurement does not refit the joint list. An all-unusable run fails. Non-finite models and numerical failures are not warnings.

Inspect `crowdscope/crowd_frames.csv`: `center_0p5`, `center_1`, `wing`, `control`, `core` and `full` report `_n` and unscaled `_mad` of residual/ERR. MAD is blank below 20 valid pixels. Wing is a proxy: (2,4.5] native pixels from the nearest fitted bright source (S/N ≥ 50, coverage ≥ 0.6) inside the core. Control pixels lie in the core beyond 1 arcsec from target and outside bright-source radii. Do not compare raw MAD directly to the scaled threshold.  CG reaching 150 iterations can restart once with unchanged tolerance and an explicit residual check.

## Select a photometry method

Run `python ~/myRomanPipeline/roman.py phot RA DEC --method METHOD --radius 3 --out NEW_DIR`.

- `l4`: read exposure Parquet catalogs, no fitting. Supply `--l4 DIR` and optionally `--local L2` for backgrounds (otherwise look for sibling L2). For a separate coadd catalog use `--method l4 --l3 data/L3 --l4 data/L4`. Only coadds with finite, positive-weight center pixels are displayed. Never pair a coadd catalog to a single exposure.
- `official`: run RomanCal SourceCatalogStep on L2, without CrowdScope. Requires RomanCal and CRDS.
- `crowdscope`: blind native-frame fit without RomanCal reruns. L4 is not a prior.

`official` and `crowdscope` also read local same-exposure L4 by default (`--l4 DIR` or sibling L4). Missing references never trigger a network transfer or fallback fit for comparison. See `l4/availability.csv`. Use `--no-l4-compare` to opt out. Normal plots for all three single methods share `figures/unified/Ranked_8.pdf`, `Rank.csv`, `entries.csv` and `Overview.pdf`. If a reference is available, `Compare_8.pdf` pairs rows at the same sky center; `L4/Ranked_8.pdf` independently ranks the reference; `pairs.csv` records mutual, ambiguous, unmatched and missing-reference rows. See `summary.json` → `unified`; a missing background or `--limit 0` prevents stamps. Keep original method-specific figures separate.

Common display: 1.32 arcsec, north up, east left, same raw scene on both rows, not deblended. Mean of locally resampled valid L2 in MJy/sr (strict display mask), or weight-averaged L3. RGB uses F213/F158/F106 when available. Rows count entries, not independent detections. R/O IDs group rerun/archive positions by complete linkage within `--match` (default 0.10 arcsec), no two entries per file. S IDs rank joint CrowdScope positions. IDs are run-local. Only unambiguous same-exposure pairs passing both flag and S/N checks enter the flux ratio panel. A missing match is not an upper limit. CrowdScope fluxes are finite-template estimates.

To render existing finished single-method tables without rerunning photometry:
`python roman.py phot RA DEC --method crowdscope --rank-from OLD --local data/L2 --l4 data/L4 --radius 3 --out NEW`. Match the original method, coordinates and search radius. The prior fingerprint is checked. This also works with `official` and exposure `l4`.

- `all`: separate L4, RomanCal rerun and CrowdScope branches. Inspect summary.json and branch availability before interpreting comparisons. photometry.csv has separate reference blocks; do not count repeated CrowdScope rows twice. catalog.csv classes refer to L4; rerun_class refers to reruns. Direct L4 vs rerun matches are in comparison/l4_vs_rerun.csv.
- `dual` (legacy default): CrowdScope vs one reference per exposure, controlled by --official as below.

For L2 methods use --local DIR to avoid remote staging. The new figures/ reports include Positions, and where CrowdScope is available Ranked_8, Compare_8, Fluxes and index.csv. White markers indicate the candidate, yellow marks the target. Neighbor subtraction is not independent detection. Detection is a display statistic, not sigma. --limit controls plotted sources. --diagnostics enables native-frame plots. To redraw an existing run without refitting: `python ~/myRomanPipeline/roman.py phot RA DEC --plot-only --out EXISTING_DIR`. Older caches may require the original local L2 paths. New reports go into plots_*.

## Dual PSF photometry: `phot`

```bash
R=~/myRomanPipeline/roman.py
python "$R" phot 267.278701 -27.542513 --radius 30 --plan
python "$R" phot 267.278701 -27.542513 --radius 30 --out ./photometry
# Offline archive-product comparison on mounted files; smaller initial field
python "$R" phot 267.278701 -27.542513 --radius 3 --local ./L2 --l4 ./L4 --official archive --filters F158 --limit 5 --out ./test_f158
```

Use an empty or new output path. The default radius is 3 arcsec; maximum 30. The center must fall in each selected L2. The field is not guaranteed to be fully covered. Local discovery follows the other stages; specify `--local` for reproducibility. A sibling L4 tree or co-located files are detected automatically. `--archive` forces MAST discovery; `--plan` lists candidate L2 only. For phot, remote mode streams original ASDF and Parquet bytes via the public Roman product service, with an exact-name STScI public bucket fallback, not parsed get_product objects. It requires authorized access and temporary space for full selected inputs. Remote staging paths in inputs.csv expire on exit. No passwords or tokens belong in command arguments.

Use a Roman environment with numpy, scipy (cg with rtol), astropy, asdf, gwcs, roman_datamodels, pandas, pyarrow and matplotlib. The native kernel currently checks RomanCal **1.2.0** WFI imaging L2 in DN/s before FluxStep, with completed calibrations. It rejects other calibration versions, unsupported units, inadequate reference stars, poor registration and excessive memory demands. Start small in dense fields. `--limit` controls only the source atlas (nearest 20 by default), not the fit; `--no-figures` retains all tables.

1. CrowdScope searches independently on the native L2 exposures, without catalog seeds. Frame-specific empirical PSFs, relative translations to the first frame, iterative residual peaks (up to five passes), shared positions and signed per-frame sparse fits. This general implementation is not bit-identical to an older target-specific pipeline. IDs are run-local. Amplitudes are converted using local pixel solid angle and photometric conversion. They are finite-template estimates, not infinite-aperture fluxes. Errors are conditional. A forced measurement is not a fresh detection.
2. `--official auto` uses same-parent L4 first. If unavailable or invalid it tries RomanCal `SourceCatalogStep` per full exposure; this can be expensive and requires romancal and accessible CRDS references. `--official archive` disables that fallback. `--official rerun` ignores existing catalogs. Archive and rerun are distinct in the log. No multiband or time-domain pipeline is assumed. Missing references are not non-detections. Check `summary.json`: COMPLETE refers to input processing only, PARTIAL means a reference or requested reconstruction is missing; no usable official catalog is a nonzero failure. Check official/availability.csv for each file and errors.
3. Compare native-exposure catalog `ra,dec` by unique mutual nearest neighbor within `--match 0.10` arcsec. Multiple neighbors are flagged. The strict diagnostic requires no ambiguity, valid CrowdScope coverage, positive errors, both S/N >= 5 and zero PSF, warning and both image flags. A/B: strict pairs within/outside `--tolerance 0.20` of unit flux ratio (a review rule, not a statistical significance test). C/D: unpaired CrowdScope position / official record; E: review, including missing reference. Do not infer completeness or true counterparts from these labels.

Outputs: `catalog.csv` is the distance-sorted CrowdScope master with per-class counts (B before A; C only if no mutual association, otherwise E). `photometry.csv` is the full outer comparison including D, keyed by file and source_id or official label. `comparison/` contains matches and per-filter summaries. `official/` and `crowdscope/` contain branch tables, coverage and fit diagnostics. `figures/` contains native exposure overlays, per-source cutouts and signed fluxes by exposure, and strict-pair comparisons. Blank cells represent missing values. Rows in other filters can refer to the same star.

Optional `--epsf-dir DIR`: search a local CRDS tree for the exact historical ePSF named by each L4. Requires romancal 1.2.0. Produces five-panel comparisons for selected interior sources when a reconstruction is available. Uses default jitter matching and unflagged positive L4 PSFs, with a shared CrowdScope background. This is a reconstruction, not an archived official residual or a fair test of independent predictive accuracy. Never infer a missing source from a residual alone.

## Coordinates copied from a paper or catalog

RA and Dec use ICRS decimal degrees. Both `−27.542513` (Unicode minus, U+2212) and `-27.542513` (ASCII) mean the same southern declination. For a Nexus checkout in `~/myRomanPipeline`, list candidate products without starting reduction:

```bash
python ~/myRomanPipeline/roman.py 267.278701 −27.542513 --plan --archive
```

Archive discovery needs a working connection to MAST. To test the parser offline, run `python ~/myRomanPipeline/roman.py test`. To update figure styling on older mosaics, use `--plot-only` as shown below.

## Quick start: local data

Run these commands in a new working directory. Change `DATA` to point to your own L2 files. The example coordinates are not program defaults. Replace both values together when changing fields.

```bash
R="$HOME/soft/myRomanPipeline/roman.py"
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
| `python "$R" 177.00003001549 -62.20691022592` | Filter and input file names. Local matches are not a complete archive census. |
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

### Replot an existing mosaic offline

From the project directory containing `mosaic/`:

```bash
python ~/myRomanPipeline/roman.py mosaic 267.278701 -27.542513 --out ./mosaic --plot-only
```

Use the original coordinates. The directory must contain config.json and every completed band FITS, not just review.zip. Do not pass --archive, --scale, --filters or input paths. No MAST lookup, raw exposures, romancal execution or Drizzle is needed. Read the printed `Plots:` path: each run creates a fresh `plots_*` folder with images, plot_report.json and plots.zip. RGB requires at least three bands. L3 plots require the cached comparison FITS and metrics JSON; missing comparisons are reported. The red cross spans 0.8 arcsec tip to tip on each axis with a 0.2 arcsec central gap.

### Choose RGB channels independently of the science filters

`--filters` selects exposures during reduction. `--rgb RED GREEN BLUE` controls only the displayed channels; order matters. `--rgb-mode` selects a recipe instead. Both options work with `preview`, `mosaic` and `mosaic --plot-only`. Keep all files from the checkout together, including `wfi_rgb.py`.

```bash
# Use a completed six-band directory; keep every FITS and all monochrome plots.
python ~/myRomanPipeline/roman.py mosaic 267.278701 -27.542513 --out ./mosaic --plot-only --rgb F213 F158 F106
# Render all applicable presets side by side, without running Drizzle again.
python ~/myRomanPipeline/roman.py mosaic 267.278701 -27.542513 --out ./mosaic --plot-only --rgb-mode all
```

| Mode | Red | Green | Blue |
|---|---|---|---|
| nir | F213 | F158 | F106 |
| wide | F213 | F158 | F062 |
| galactic | F184 + F213 | F158 | F062 + F106 |
| multi | F184 + F213 | F129 + F158 | F062 + F106 |

`auto` (default) uses nir when possible, otherwise longest, middle (longer middle for an even count) and shortest by filter number. Fewer than three filters give monochrome output only in auto mode. Explicit recipes require all listed filters; a custom triplet requires distinct bands. `all` skips unavailable presets, falling back to auto if none fit. `RGB.png`, `RGB_clean.png` and the RGB zoom use the primary recipe. `all` also produces named RGB images and `RGB_Comparison.pdf` / `.png`. The comparison sheet uses a shared bounding box around the union of visible areas, without markers; individual plates retain the full grid and marker. See `rgb_config.json` for weights, selected bands, skipped options and common pixel counts.

Each participating filter must be valid at a displayed pixel. Only the selected filters constrain the RGB footprint. Grouped channels average independently stretched intensities, not physical fluxes. The recipes are display choices, not official photometric calibrations. A red marker shows the requested position even if that position has no usable coverage.

### Start over safely

New runs accept a missing or empty output directory. A nonempty directory is protected by default. Use only one mode at a time, and never run concurrent writers on the same output directory.

```bash
python "$R" mosaic 177.00003001549 -62.20691022592 --local "$DATA" --filters F158 --scale 0.5 --no-l3 --out ./mosaic --overwrite
```

`--overwrite` starts a full reduction. Before writing it renames a recognized previous run to a sibling `mosaic.backup-*` directory. Ensure space for both copies. It will not clear an unrelated directory. A failed rebuild leaves the previous run in its backup.

### Resume or inspect a previous mosaic

```bash
python "$R" mosaic 177.00003001549 -62.20691022592 --local "$DATA" --filters F158 --scale 0.5 --no-l3 --out ./mosaic --resume
```

Keep the same coordinates, scale, inputs, L3 settings and romancal version. Resume accepts the current script or the explicitly checked versions cbaa670, 19ae9ec, 60893fa, c6b8bb2 and 6b823cf. It rebuilds the grid, reuses validated band FITS and runs missing bands and requested comparisons. It may access MAST. The original config.json stays intact; resume.json records the new invocation settings. For metadata review only, pass `--script /path/to/original/wfi_stage1.py` to `review`. Do not edit the recorded hash. The review checks metadata, not photometric accuracy.

For individual arguments, run `python "$R" STAGE --help` with `l2`, `preview`, `core`, `mosaic` or `review` in place of `STAGE`.

## Gaia and absolute registration

For RomanCal/STCAL GAIADR3_S3 instead of ESA, check `python roman.py gaia versions --backend s3` locally. See GAIA.md for `--backend s3 --release dr3` and offline `detector calibrate --gaia-backend s3`.

See [GAIA.md](GAIA.md) for version probes, offline cache replay, Gaia-mode calibration and held-out comparisons. `python roman.py gaia versions --online` checks ESA table metadata only. Use `python roman.py gaia -h` for available commands.

## Integrated archive, detector and simulation tools

Run `python roman.py detector -h` and `python roman.py planning -h` from the installation directory, or use an absolute path to roman.py from your working directory. See [DETECTOR.md](DETECTOR.md) and [SIMULATION.md](SIMULATION.md) for the complete offline examples. New simulator commands: `planning check`, `planning simulate`, `planning review`, `planning recovery`. Review and recovery reuse a saved simulation. New detector modes: `dq`, `compare`, `saturation`. `calibrate` still defaults to core; request `--full --abs-refcat LOCAL_FILE` for source extraction and local absolute alignment. Do not infer alignment from equal pixel arrays.

```sh
python roman.py archive --manifest archive.json --ids 24
python roman.py archive --manifest archive.json --ids 24 --check-origin
```

IDs above are examples, not persistent archive identifiers. `--check-origin` requests resolver metadata online only for explicit frozen IDs; it does not fetch product bytes or print signed URLs. Transient origin resolution failures are retried after 1/2/4 s. Exhausted IDs are summarized with nonzero exit after checking the next IDs. L1 still needs MAST resolution; PUBLIC alone does not imply anonymous S3 access. A CAOM metadata timeout is retried once, independently of WFI. Preserve gaps. L1 accepts the dedicated Roman HTTPS endpoint only for matching public uncal objects. `--download` remains a separate explicit operation. Install the whole tree: `coord.py` has been renamed to `roman_coord.py` to prevent shadowing GalSim's external coord package. Never overlay this version onto an older directory containing coord.py.

### L1 address resolution

`archive --resolver auto` (default) prefers Astroquery MastMissions for L1. With missing or incompatible Astroquery it can fall back to the previous MAST JSON API. Other levels retain existing behavior. `--resolver astroquery` selects only the Astroquery gateway; `--resolver legacy` selects the old resolver. These switches affect address resolution, not inventory queries. Both need a working connection to MAST. The adapter fixes the mission to roman_wfi and uses a restricted anonymous session to read redirect headers only. It uses internal session and mission-list attributes tested with Astroquery 0.4.12; rerun test_archive_l1 after upgrades. Signed links are transient; never paste them into logs.

```sh
python ~/soft/myRomanPipeline/roman.py archive --manifest target.json --ids 13 150 --level 1 --kind uncal --out ./data --resolver astroquery --check-origin
```

Replace the example IDs with IDs from your own manifest. Replace `--check-origin` with `--download --keep-going` only after confirming selection. Resolution is not a transfer test.

## Offline full-frame candidate checks

```sh
python ~/soft/myRomanPipeline/roman.py vet --difference ./difference --local ./data/L2/F062 --l4 ./data/L4 --sources D00005 D00002 --out ./vet_selected
```

Use a new output directory. Replace `--sources ...` with `--top 10` for ranked review. Omit `--l4` if catalogs are unavailable. Screen.csv keeps every input rank. R = |AB + BA| / (|AB| + |BA|); opposite signs with R <= 0.35 indicate approximate reversal, not independent evidence. Selected IDs are local to Rank.csv. Replay.csv checks repeatability. Read Vetting.pdf alongside Frames.csv and Vetting.csv. FITTED means the fit ran. Diagnostic contrast >= 5, residual fraction > 0.65 and excess concentration > 0.10 are review heuristics, not calibrated significance or rejection criteria. HOLD is not valid photometry; edge and missing data are not upper limits. Check discovery_status in run.json before interpreting coverage.