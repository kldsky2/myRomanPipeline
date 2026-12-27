# Offline multi-source L2 recovery

Run from the directory containing roman.py. Use a new destination each time.

    python -B roman.py planning recovery --input DIR --all-sources --sky 21 30 --sky 25 40 --out NEW

Use saved simulation.asdf, scene.ecsv (or --scene), planning.json and truth.ecsv as described in SIMULATION.md. No simulation or download occurs. Choose --source-id instead of --all-sources for one ID. One sky without --all-sources retains the single-source report and plots. Repeating --sky selects batch output even for a single selected source. Default sky: 25 40 pixels; require 20 < inner < outer <= 49. Sky indices start at one in request order.

The model is opened once and the full-image counters are computed once. Each measurement uses the single-source Photutils exact radial profile and curve of growth, valid pixel centers in [inner, outer), and a sigma-clipped median (3 sigma, five iterations). No deblending, aperture correction, uncertainty propagation or automatic choice of sky is made.

## Output contract

- summary.csv: one row per scene ID, sky index and outer radius (1 through 20 pixels). summary.json: run status, prior warnings, full-frame counters, failures and per-source/sky results. recovery.zip contains both summaries and the relative output tree, not the input image. Batch mode does not render plots.
- source_ID/sky_INDEX/: recovery.csv, radial.ecsv, qa.json, flags.ecsv (per bit) and mask_pixels.ecsv (per excluded pixel). The latter is a sparse detector position map in the 101 by 101 cutout, sorted by distance from the fractional WCS center. DQ, DQ2, invalid SCI/ERR and 11 by 11 core membership are retained. Distances are in pixels; blank/null means no such pixel in the cutout. Single-source review also writes this map.
- product_status preserves the manifest status (LEGACY if absent). source_status reflects the local core only (CLEAR/HOLD) or FAILED. aperture_status describes exact usable area (FINITE_APERTURE, MASKED below 0.999999 coverage, EMPTY, or NOT_MEASURED). status and quality retain the conservative gate. A prior HOLD or excluded core pixel suppresses ratio_uncorrected; diagnostic_ratio is an explicitly ungated engineering diagnostic, never acceptance. Failed measurements retain failure.json and 20 placeholder rows. Any HOLD or source failure returns nonzero after packaging. Product validation and storage errors can stop before packaging.
- ring_net_nJy is the exact annular contribution between consecutive integer radii. delta_net_nJy compares each sky to the first requested sky at fixed radius; predicted_delta_nJy = -K A delta_sky_DN_s with K in nJy per DN/s and A the valid fractional area in square pixels. No replacement baseline is chosen if the first fails. Ratios use input maggies times 3631e9 nJy.

## Engineering regression only

    python -B -m unittest test_recovery_batch test_simulation_review

The fake ImageModel and synthetic catalogs test software behavior, not scientific performance.
## Scene, blank and energy controls

```bash
python "$R" planning scene 100 -20 --band F106 --magnitudes 20 21 22 23 24 --spacing 45 --out grid
python "$R" planning recovery --input "$SIM" --all-sources --sky 25 40 --sky 21 30 --sky 35 49 --growth-plot --apcorr "$REF" --out batch
python "$R" planning blank --input "$SIM" --sky 25 40 --sky 21 30 --sky 35 49 --near 1 2 --seed 7 --out blank
```

The scene center is an ICRS source position, not a telescope pointing; N magnitudes produce an N by N grid with spacing in arcsec. Supply the resulting scene.ecsv to planning check before rendering. Use actual isolated IDs with `--near` or omit it for global blanks. Existing L2 simulation and embedded truth required. Blank output uses fixed 5/10/14/15/20 pixel radii and a 14-15 annulus; measurements.csv and summary_nJy.csv contain signed fluxes, counts and scatter, not independent noise realizations. Local groups are named by source ID. This command measures blanks only. A global HOLD remains HOLD.

`--growth-plot` writes growth.pdf, PNGs and binned.csv for measurable rows. `--apcorr` is optional. Select the appropriate local reference for the exposure context yourself. The adapter uses RomanCal 1.2 internal `get_ee_spline` and local WCS solid angle, without extrapolation. `ee_diagnostic_ratio` is computed only for clear cores and complete apertures; it does not repair masked PSFs, sky self-subtraction or photometric calibration. Original status and ratios are retained. No global correction is inferred.
