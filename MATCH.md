# Offline exposure matching

    python -B roman.py match --run "$DUAL" --l4 "$L4" --out "$NEW"

The dispatcher can call `phot_audit.main(argv)` with the stage name removed. Add `--competition TARGET REMOVE` using two run-local CrowdScope IDs for the optional deletion test. Use a new directory outside both input trees. No download, L2 access, source search, official rerun or change to the dual run is needed.

## C01: position sensitivity

`inputs.csv` defines the exposures. The dual summary and complete, unique `crowdscope/photometry.csv` grid are required. Only exact single-exposure `_cat.parquet` products are eligible. The reader checks Roman parent filename, detector, band and nJy metadata as in `phot_official.read_l4` (L4-only mode). It does not verify L2 timestamps. Duplicate product paths resolving to different files are fatal. A missing or rejected product is not evidence of a non-detection.

- `coverage.csv`: product, row count, availability and rejection reason per exposure. Check this even on exit code zero.
- `matches.csv`: one row per CrowdScope measurement, estimator and radius, not a census of unrelated L4 objects. The full original catalog is read before a conservative declination cut. `official_ra/dec` are ordinary centroids; `ra_psf/dec_psf` are PSF positions (degrees). Each estimator is matched independently at 0.10 and 0.05 arcsec using spherical mutual nearest neighbors, with ties rejected. Missing PSF coordinates never borrow centroids. `invalid_reference` counts unusable positions before the cut. Interpret label only together with file. Read label as a string to preserve integer precision.
- `strict` uses `phot_compare.assess`: unique isolated pair, OK coverage, finite fluxes and positive finite errors, both S/N at least five and zero psf_flags, warning_flags, image_flags and image_flags2. Only strict rows have a CrowdScope / official PSF flux ratio. A/B distinguish ratios within/beyond 20 percent of unity, not significance.
- `sensitivity.csv`: compare labels, separations and quality side by side. `changed` means a label was gained, lost or replaced; `strict_changed` tracks eligibility. Blank comparisons are unavailable. `statistics.csv` and `by_band.csv` count measurements, not distinct stars. Available includes unmatched and conflicted rows.

## C02: conditional pair competition

`competition.csv` is independent of L4 availability. For each usable cached exposure, reconstruct the two templates using the fitted local mapping, pixel area and empirical PSF. Add their original contributions back to the cached residual. With all other sources, positions and background fixed, fit both amplitudes and then only the target, using identical valid pixels on the union of supports and inverse error variance weights. Signed fluxes are allowed. Compare original and refitted amplitudes first. `removed_njy` is the target after neighbor deletion; `shift_njy` is its change from the two-source fit. `delta_wrss` is the increase in weighted residual sum of squares. Compare repeat exposures within a band. Missing cache fields or invalid pairs can yield unavailable rows.

This is a conditional sensitivity test, not a new blind search, full scene optimization, independent detection or calibrated significance. Shared positions, model errors and pixel covariance limit interpretation. Do not use summed flux as confirmation.

## Checks

    python -B -m unittest -v test_phot_audit
    MATCH_RUN="$DUAL" MATCH_OUTPUT="$NEW" python -B -m unittest -v test_phot_audit

The second command enables a read-only regression for a dual run with the same archive coverage, default 0.10 arcsec matching and a competition pair usable in every frame. It compares strict identities and ratios to the saved comparison and checks both refitted amplitudes and residual ordering.