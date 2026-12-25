# Field tools

Run from the repository root or use absolute script paths. Each script accepts `main(argv)` without the stage name. Dispatcher mappings for integration: `difference` → `roman_difference.py`, `catalog` → `roman_catalog.py`, `shape` → `roman_shape.py`. No archive discovery, calibration, installation, or entry-point changes. All coordinates are ICRS decimal degrees, RA in [0,360), Dec in [-90,90]. Supply a **new** output directory. Failed runs may leave partial files: require a successful exit and the final JSON report.

## Image contract

Use small, already calibrated local FITS images. The first SCI extension takes precedence over primary; the selected plane must have a 2-D celestial WCS without distortion and a BUNIT (primary metadata fallback). Provide the WCS on the image itself. No ASDF/GWCS, alignment, unit conversion, zero-point correction, or large-mosaic streaming. Invalid pixels: nonfinite values, nonzero DQ/MASK, nonpositive WEIGHT/NEXP/ERR. Optional ERR is one sigma in image units. WEIGHT is coverage only. MASK outputs use 1 for invalid. Pixel coordinates are zero-based; x increases right, y up in plots. Image sums are sums of numerical pixel values, not integrated physical fluxes: for MJy/sr, apply pixel solid angles separately.

## Difference

```sh
python roman_difference.py 100 -20 --reference ref.fits --epochs e1.fits e2.fits --reference-psf ref_psf.fits --epoch-psfs p1.fits p2.fits --radius 5 --animate --out diff
python roman_difference.py 100 -20 --reference ref.fits --epochs matched.fits --fwhm 2.4 --out direct
```

Require distinct paths, identical shape, grid, FILTER and BUNIT. Supply epochs in chronological order. Verify registration, time standard, reference independence and flux scale yourself. The MJD-OBS axis is used only if present throughout with consistent TIMESYS labels; otherwise the plot uses input index. No time conversion. GIF frames advance at a fixed rate, highlighting the current epoch on the same curve. Each PNG shows the matched science plane, difference (common symmetric stretch) and series.

With both PSF options, supply finite, sky-subtracted, odd-sized, centered, native-pixel **measured** FITS stamps, one per input in order. The program normalizes positive sums but cannot verify centering or provenance. D = science * referencePSF − reference * sciencePSF, where * is linear convolution. Reject incomplete kernel footprints including boundaries; do not interpolate masked pixels. The effective PSF is the convolution of the two kernels. Without stamps, directly subtract already matched data. Only specify `--fwhm` for an explicitly assumed common Gaussian in pixels; otherwise PSF columns are blank in direct mode.

`diff_NNNN.fits`: D before sky subtraction, MATCHED, REFERENCE, MASK and optional RESIDUAL (PSF and fitted constant removed). `series.csv` follows input order. Aperture: Photutils exact circular overlap at the forced position, default radius R=3 pixels, clipped median sky from 2R–3R, no aperture correction. Insufficient sky or incomplete aperture aborts. PSF: linearly shifted unit-sum template plus free constant, unweighted linear least squares within 2R; inspect fit_rms and residuals. Both allow negative changes. When both ERR planes exist, errors propagate linear weights through reverse kernels assuming independent input pixels, fixed PSFs and fixed aperture sky. No uncertainty for sky estimation, PSF systematics, resampling correlations, or shared-reference covariance between epochs. `run.json` records arguments, units, target pixel and axis. No transient classification or absolute light-curve calibration.

## Catalog

```sh
python roman_catalog.py 100 -20 --local objects.csv --cols RAJ2000 DEJ2000 --radius 1 --out cone
python roman_catalog.py --sources targets.csv --source-cols ra dec --local objects.csv --cols ra dec --radius 0.4 --out pairs
```

UTF-8 CSV with headers (default `ra,dec`); radius in arcseconds. Astropy spherical all-pairs matching includes wraparound. `matches.csv` contains one-based input data-row numbers, both coordinates, separation, candidate and reverse counts, ordered by target then separation. UNMATCHED retains the target; AMBIGUOUS means multiple candidates or an external row shared by targets. UNIQUE is geometric only. No proper-motion propagation, epoch reconciliation, probability model or tie breaking. Preserve original CSVs for IDs and ancillary columns. `run.json` records input paths and counts.

Network disabled by default. Only with separate network authorization, replace `--local FILE` in the single-position case with `--online astroquery` (MAST Pan-STARRS DR2 mean) or `--online tap` (PyVO synchronous fixed SELECT against MAST mean_object). Omit `--cols`. These send coordinates and radius (maximum 1800 arcsec), never upload a catalog or accept arbitrary SQL, and save `external.csv` with objid, ramean, decmean. No fallback to remote on local failure. Remote schema, row limits, completeness and availability are **not verified offline**.

## Shape

```sh
python roman_shape.py 100 -20 --image field.fits --size 51 --out morphology
```

Use an isolated galaxy with surrounding blank sky. Strict odd square cutout (at least 11 pixels), clipped median sky at radii ≥0.4 times width; Photutils moments use interior pixels above twice the clipped sky scatter. Astropy bounded TRF fits a pixel-center sampled single Sersic2D on all valid sky-subtracted pixels, weighted by inverse ERR when available. `shape.json` reports cutout origin in the parent, local centroid and sigma axes, ellipticity 1−b/a, angle in radians from +x toward +y (not sky PA), fitted ICRS center, amplitude at r_eff, r_eff in pixels, index n, active bounds and residual RMS. `shape.fits` contains data minus sky, MODEL, RESIDUAL and MASK; `shape.png` compares them. Inspect bound hits, centering, neighbors and residuals. No PSF deconvolution, deblending, fit uncertainties or weak-lensing calibration. Observed shapes only.

## Offline checks and references

From the repository root run `python -B test_field_ext.py -v`.

Synthetic engineering tests only; network connections blocked during cases. No live service or real observation validation. STScI `roman_notebooks` references: `time_domain_analysis` (forced aperture/PSF series, subtraction diagnostics and animation), `catalog_database_access` (Astroquery and TAP), `measuring_galaxy_shapes` (cutouts and moments). The Sersic fit is an additional image-domain diagnostic, not the notebook's shear estimator.