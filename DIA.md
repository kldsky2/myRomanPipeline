# Full-frame and target-centred local difference imaging (RAP02 / RAP03 / RAP04)

These are analysis stages, not Roman product levels. All results are exploratory. For published RAPID products use [rapid](RAPID.md); the older aligned-FITS `difference RA DEC` command is unchanged.

## Start with the science question

**No target coordinates?** Search the common sky of two local same-filter WFI L2 images, without any catalog or forced position:

```sh
conda activate roman_analysis
python ~/soft/myRomanPipeline/roman.py difference search --pair A_cal.asdf B_cal.asdf --full-frame --out NEW
open NEW/index.html
```

`search` alone defaults to an **exploratory Gaussian FWHM of 1.5 output pixels**, not an estimate from either exposure. Override with `--fwhm` (0.8–8). This template affects the signed flux and score, not the SFFT kernel width. Check `settings.fwhm_defaulted` in `run.json`. Never interpret the default as calibrated photometry. AB is B minus matched A; BA is the reverse, not an independent confirmation.

- `--full-frame` excludes RA DEC, `--search-radius` and `--partial-forced`. Default `--scale 0.11` arcsec/pixel, `--size 513` (odd tile width 49–1025), `--half 2`, `--threshold 5`. Each frame is loaded once. Sample both native perimeters on one north-up ICRS TAN plane tangent at A's center. Tile the intersection of their bounding boxes, not a rectangular assumption of validity. Tile overlap is at least twice max(12, kernel half-width + template radius + 2) pixels. `x0,y0` may be negative for padded tiles. Grid limit: 100 million pixels. Memory also depends on full input arrays and candidate count; large atlases can be slow.
- Project each tile with the build-stage bilinear, ERR and DQ/DQ2 rules. Require joint valid kernel support for training and difference pixels, full template support for blind scores, and a border for local maxima at internal seams. Same IPAC RAPID SFFT routine both ways, local backgrounds, kernel and empirical MAD per tile. The existing 8-pixel central training exclusion applies per tile, not to detection. Variables outside it may bias the fit. No alternate subtraction fallback.
- `coverage.fits` is the union of actually searched pixels in the global WCS: 0 neither, 1 AB, 2 BA, 3 both. `tiles.csv` records offsets, common pixels, directional status, scatter, raw counts and skip/error reasons. Overlap makes tile counts non-additive. `PARTIAL` means at least one tile or direction was skipped or failed. No searched pixels yields `FAILED` and exit 1 with diagnostics; disjoint bounds yield only `tiles.csv` and `run.json`. Invalid inputs fail before publication. Zero candidates with coverage is different from a failed search.
- `AB.csv` and `BA.csv` keep signed peaks. Collapse same-direction, same-sign repeats within one pixel on each axis, preferring greater edge clearance, then larger absolute score, then earlier tile. Pair mutual nearest neighbors within one Euclidean grid pixel; keep both signed measurements, sign disagreements and one-sided detections. `Rank.csv` orders all positions by decreasing maximum absolute score, then y, x. `ra,dec` are ICRS degrees (AB preferred), `x,y` zero-based; `ab_row,ba_row` are one-based directional rows. `ab_delta_njy,ba_delta_njy` are signed template coefficients, not total fluxes. Missing is not zero. Scores are **not** Gaussian significances or corrected for trials.
- `index.html` links to `Atlas.pdf` pages. `Map.png` shows coverage and positions. Stamps are 25 pixels wide; A/B use the selected AB tile if available, both use a shared intensity range. All four panels use the same sky center. An open black circle marks an offset reverse peak. Gray indicates invalid or unavailable data. Full-frame mode does not save build/detect trees for `atlas` replay. Optional `--catalog` associations are appended after ranking.

**Offline smoke test** (new directories, synthetic only, includes dither, RA wrap, opposite signs and a DQ2-vetoed injection):

```sh
python -B test_dia_full.py --fixture synthetic
python -B roman.py difference search --pair synthetic/A_cal.asdf synthetic/B_cal.asdf --full-frame --size 105 --out SyntheticTiles
```

## Target stamps and cached reports

**Already have detections?** Use `atlas` with the saved **detect** directories. Keep their build folders alongside them. If moved, add `--build PATH` and `--reverse-build PATH`. Omit `--reverse` for a single direction. No new measurement or network access. Keep the original threshold; use a fresh output folder.

```sh
conda activate roman_analysis
python ~/soft/myRomanPipeline/roman.py difference atlas --run AB_detect --reverse BA_detect --out Peaks
open Peaks/index.html
```

**Known center?** Use `search RA DEC` (default stamp width 129). It calls the existing RAPID SFFT kernel in both directions and the local detector. Override the exploratory FWHM when known. These outputs are not official alerts. For distinct empirical PSFs, stacks or multiple epochs use the separate build/detect commands below; this atlas requires a single pair.

```sh
python ~/soft/myRomanPipeline/roman.py difference search 30 20 --pair a_cal.asdf b_cal.asdf \
  --fwhm 1.5 --partial-forced --out Pair
python ~/soft/myRomanPipeline/roman.py difference atlas --run Pair/AB_detect --reverse Pair/BA_detect \
  --search-radius 3 --catalog L4=phot/figures/unified/L4_Rank.csv --match-radius 0.12 --out Inner
```

- A is the first exposure; AB means B minus matched A. Reverse is a stability check on the same inputs. Center photometry may be HOLD or PARTIAL_MASK without vetoing blind peaks. No static table is required. `--partial-forced` affects the center only. The `search` folder retains AB, BA, AB_detect and BA_detect for future reuse.
- `index.html` links directly to each stamp page, `Atlas.pdf` includes the locator and up to three positions per page. `Map.png` and `Unmarked.png` show the AB field; numeric labels are suppressed above 80 positions. Positions are frozen before plotting. Stamps are 25 pixels wide; symmetric difference limits are shared across directions and clip at approximately the 99th percentile of absolute residuals. Gray is masked and beige is outside the stamp input. A missing peak is not zero flux.
- `Rank.csv` uses one-based input row numbers and zero-based output pixel positions. Pair mutual nearest neighbors within one pixel (ties: first input row), regardless of sign. Preserve unpaired peaks. Rank all positions by great-circle distance to the input center in arcseconds, preferring the AB peak when paired, then apply optional `--search-radius` to these positions. It limits reporting, not processing, and does not expand the original field. `run.json` separates row counts, selected peaks, sign reversal, and center status. No strict center measurement is required to produce a report.
- Repeat `--catalog NAME=PATH` for static Rank.csv files (degrees, unique rank/source_id/id). Association is positional after ranking, not independent photometry or per-exposure validation. Check coverage, table limits and filter provenance yourself. `NO_MATCH_IN_TABLES` only means no nearby entry in the supplied tables. `AMBIGUOUS` preserves multiple or flagged neighbors. With no tables, `NOT_REQUESTED` is not a non-detection. Do not use repeated per-exposure photometry rows as a static rank table.

## Environment and reproduction

Use `conda activate roman_analysis` or a Python environment with the project dependencies (numpy, scipy, pandas, astropy, matplotlib, photutils, asdf, roman_datamodels). For SFFT install `sfft==1.7.3` and put `modules/sfft` from [Caltech-IPAC/rapid](https://github.com/Caltech-IPAC/rapid/tree/03b3e75f85e179c72468bae7f760daa2fb9da7a8/modules/sfft) on PYTHONPATH, including sfft_lowmem.py. Pin the revision shown. No network access is required at runtime. Tested with the NumPy backend. See also [RAPID image differencing](https://roman-rapid.readthedocs.io/en/latest/system/difference.html).

```sh
conda activate roman_analysis
python -B -m unittest discover -s ~/soft/myRomanPipeline -p 'test_dia*.py' -v
# Replace coordinates, files and effective PSFs with your actual values.
python ~/soft/myRomanPipeline/roman.py difference build 30 20 --refs ref1_cal.asdf ref2_cal.asdf \
  --epochs sci1_cal.asdf sci2_cal.asdf --method sfft --size 129 --scale 0.11 \
  --epoch-psfs p1.fits p2.fits --out ./DIA_build
python ~/soft/myRomanPipeline/roman.py difference detect --run ./DIA_build --threshold 5 \
  --crowd ./phot/crowdscope/photometry.csv --radius 0.12 --out ./DIA_detect
```

Choose new directories. `--crowd` is optional and never launches a new fit. For a Gaussian demonstration only, replace `--epoch-psfs ...` by `--fwhm 2.35`. For `--method cross` or `--method zogy` also provide `--ref-psf` or `--ref-fwhm` for the stack. All PSFs must be centered on odd square stamps and represent the **resampled** grid. A native detector PSF is not generally the correct effective PSF. FWHM is in grid pixels. Image order follows the input list; forced.csv is sorted by UTC MJD.

## Level 2

- Use disjoint calibrated exposures in one filter. Distinct files and basenames are checked; check that renamed copies or overlapping coadd parents are not reused. Only pre-calibrated Roman WFI L2 ASDF and celestial FITS with ERR, band, units and time are accepted. DN/s ASDF uses the photom conversion. For DN/s FITS supply `--fits-conversion` only if identical across all inputs. Surface brightness times tangent-plane pixel area gives nJy per grid pixel. UTC start preferred, FITS mean time allowed when absent.
- Native WCS/GWCS to north-up ICRS TAN, bilinear interpolation, conservative masks including DQ/DQ2; per-frame clipped constant background, equal-weight stack on complete coverage. Reference ERR is diagonal propagation only. No automatic refinement of astrometry, relative photometric scale, or PSF estimation: verify local registration, static-star residuals and gain before interpreting results.
- `sfft`: calls IPAC `sfft_rapid_crowded.run_sfft_rapid` with reference convolution, constant kernel/background, one CPU thread. Local training mask selects expanded positive reference pixels outside the central 8 pixels. Kernel half-width defaults to 2 for small stamps, not upstream 9. No SWarp, SExtractor, team PSF library or production alert cuts. No fallback on failure.
- `zogy`: local equal-scale stationary-noise Fourier implementation, not IPAC SCORR. With R,S the images, Pr,Ps unit PSFs, and vr,vs median variances, D = sqrt(vr+vs) (Pr S - Ps R) / sqrt(vs |Pr|² + vr |Ps|²) in Fourier space. Zero padding, denominator floor and cropped effective PSF are approximations. `cross` uses PSF cross-convolution. Interpolation, masks, noise correlations, source shot noise and PSF errors limit both comparisons.
- Inspect reference.fits (ERR, NEXP), diff_*.fits (signed science minus reference, SCI, PSF, MASK), SFFT kernel coefficients and run.json. Keep the build folder intact.

## Level 3

- `candidates.csv`: per-exposure local maxima of absolute empirical score in a 5x5 window, including both signs; integer grid peaks and sky coordinates, not subpixel fits or confirmed objects. No linking across epochs. `forced.csv`: fixed central PSF coefficient with fitted constant, withheld on incomplete PSF support by default. To retry fixed-center fits only, use `python ~/soft/myRomanPipeline/roman.py difference detect --run ./DIA_build --partial-forced --out ./DIA_partial`. The blind map and candidate threshold remain strict. Both modes honor the MASK extension and nonfinite pixels.
- `PARTIAL_MASK` fits the unmodified template and a constant on remaining pixels with equal weights (no difference variance plane). Exploratory gates: valid center and half-peak core, at least six pixels, 60% area, 90% absolute template mass, 80% background-projected information and two samples on each side of each axis. Require at least 256 full-window field positions outside the target overlap, applying the same missing-pixel pattern for the empirical scatter. These are correlated field samples, not independent blank apertures. Review `residual_rms_njy` and `max_loo_shift_njy` (largest flux shift on omitting one pixel). Do not treat these fits as detections. `usable` counts strict OK only; `partial_mask` and `held` are separate. A run with any masked fits remains PARTIAL. `scatter_njy` is the robust field MAD scaled to Gaussian sigma, **not** a calibrated per-source uncertainty. Score is not a detection significance. Same reference induces covariance between epochs.
- `--crowd` requires one unambiguous source ID within radius in arcseconds, same filenames and filter, OK flags and finite positive errors. Compare against the same unweighted reference mean. Formal independent-error propagation does not model blending or shared noise. Missing/ambiguous comparisons do not suppress the DIA table. Inspect run.json for comparison status, images.pdf for residuals, lightcurve.pdf for signed flux. A populated table is not science acceptance.
- Acceptance on real data requires independent controls, subpixel and PSF variation tests, empirical false-positive and recovery curves, and matching against the same upstream products. No automatic downloads or alert publication.