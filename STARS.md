# Timing and physical SED diagnostics

Two standalone offline scripts expose `main(argv=None)`. Dispatch `timing` to `roman_timing.py` and `sed` to `roman_sed.py` as sibling scripts. Keep `phot_named.py`, `phot_rank.py` and `roman_timing.py` on the script path. No image processing, calibration, remote model resolution, or changes to the official packages. Reference workflows: STScI `time_domain_analysis/time_domain_analysis.ipynb` (parallel light curves, S/N and multi-filter diagnostics) and `synphot/synphot.ipynb` (spectral elements, observations and effective flux densities). This is not a reproduction of the transient simulation or SN fitting tutorial.

## Run from the repository root

```sh
python -B test_stars_ext.py -v
RUN=./phot_all
python roman.py timing --run "$RUN" --reference l4 --sources S0002 --out ./times --fold-period 1
python roman.py sed --run "$RUN" --reference l4 --sources S0002 --out ./colors --colors F106 F129 F158
```

For a single reference branch omit `--reference`. Replace ranks, filters and example trial period as appropriate. The trial period does not imply a detection.

Use a new output directory outside the input run. `options.json` records the invocation, working directory and resolved branch. Inputs: `catalog.csv` and `photometry.csv` from a run with CrowdScope results. Legacy ranks are assigned on the entire catalog in increasing `distance_arcsec`, then `source_id`; never transfer ranks across runs. Use `--reference l4` or `--reference official` when both exist. A source must have at most one row per file in that branch. Official-only rows are not forced onto CrowdScope positions. A usable CrowdScope measurement has `flag=OK`, finite signed nJy and finite positive uncertainty; no detection cut. The input finite-template estimates are not aperture corrected. Retain the original run and local templates for provenance.

## Timing

`curves.csv` retains file identity, flags, usable mask, signed S/N, model, residuals, pull and phase where defined. Read `flux_njy,err_njy` according to `series`; PSF fields are original match metadata. Reference points require mutual, unambiguous matches with zero PSF, warning and both image flags and valid errors. No interpolation or matching by nearest time. NPZ `crowdscope/<file stem>.npz:start_time` takes precedence over CSV values for the same file. ISO starts are interpreted as UTC, not mid-exposure or barycentric epochs. Missing or invalid times are excluded from the frequency analysis but do not invalidate a flux-only constant fit.

`--comparisons S0003 C000004 ...` restricts the comparison pool. Per target and band require at least two other usable stars with S/N >= 5 in every target exposure and at least two exposures. Divide each comparison by its own median and the target by their arithmetic mean at that exposure. Without a qualifying fixed set, no relative series is made. The scaled flux remains in nJy. Propagation holds median normalizations fixed and ignores correlations. Check identifiers in `ensemble` for blends and intrinsic variability. Automatic membership does not establish stability.

`--csv PATH` adds an independent series with columns `source_id,file,band,mjd,flux_njy,err_njy` (C IDs, UTC days, unique files per source, pre-screened). It is never pooled with the cache. CSV results are always written. `constants.csv` fits each source/band/series separately by inverse variance, with chi-square and nominal survival probability for independent Gaussian errors, plus baseline, gaps, distinct epochs and search status. Pull divides by the measurement error, not the fitted residual uncertainty.

`timing.pdf` shows flux, S/N, residual, unweighted spectral window, Astropy LombScargle power and folded flux. `periodograms.csv` is present only for nonempty grids. Window = squared modulus of the mean complex sampling phasor. Require at least three distinct epochs for a window, eight and nonconstant flux for LS. Defaults: `--min-period` twice median distinct gap and `--max-period` half span, in days; not a Nyquist theorem for irregular sampling. Sparse default previews stop at 32 cycles across the baseline. Grids use about eight samples per independent spacing, at least 32 points; above 50000, narrow the bounds. An empty range, sparse cadence or degenerate power is not evidence for constancy. Fold each candidate separately or supply `--fold-period DAYS` for a common trial within a band, using the earliest block time. Inspect aliases, cycle coverage and systematics. No false alarm calibration, trials correction or detection claim.

## SED

`exposures.csv` preserves selected exposure measurements. `sed.csv` lists per-band weighted means, constant-model scatter and formal errors. AB uses Astropy nJy conversion, with linearized sigma = 2.5 sigma_f / (ln(10) f). Positive low-S/N magnitudes can be biased; zero and negative fluxes retain their uncertainties and enter fits, with blank magnitudes. Non-simultaneous means assume stationary flux. `sed.pdf` compares observed-frame fluxes and available predictions. For three distinct bands X,Y,Z (default first three sorted), `colors.csv` and the first page show field and target X-Y versus Y and Y-Z, corrected for the specified foreground. Shared covariance is minus the Y variance for both pairs. Marginal bars omit correlation. Fewer than three bands skip diagrams.

No dust correction by default. Either repeat `--extinction BAND=MAG` for every band or set `--ebv VALUE --rv 3.1` with all local responses. The latter uses `dust_extinction` F99 in its supported wavelength and R_V range. Tabulated band corrections assume flat f_nu; predictions instead attenuate each spectrum before integration. Supply sufficiently dense wavelength sampling. No dust map or uncertainty on the fixed screen is inferred.

Example additional arguments for a run containing just three filters (local paths are placeholders):

```sh
--passband F106=F106.csv --passband F129=F129.csv --passband F158=F158.csv \
--spectrum cool=cool.csv --spectrum warm=warm.csv --temperatures 3500 4500 5500 --ebv 0.2
```

Local CSV formats: `wavelength_A,throughput` (dimensionless photon response in [0,1], zero endpoints), and `wavelength_A,flux_njy` (nonnegative intrinsic stellar templates). Use increasing positive vacuum Angstroms, at least three samples, full coverage including response endpoints, and distinct model labels. Capture temperature, gravity, metallicity and library version in labels or retain the grid manifest externally. No remote libraries, guessed Roman passbands or monochromatic substitutes. Without responses the script only performs photometric diagnostics.

`synthetic.csv` records pivot wavelengths, intrinsic and screened Synphot `Observation.effstim` values for each supplied band. BlackBodyNorm1D defaults to 2500–12500 K by 250 K; each `--spectrum` adds a stellar grid member. `fits.csv` requires at least two usable bands with responses. Profile a nonnegative scale for each fixed shape by weighted least squares in observed signed flux. Compare only on the same bands. All ties are marked; a boundary scale of zero carries no shape information. Fixed-shape degrees of freedom do not account for grid selection. Two bands are weak constraints; scale is not a radius or distance estimate. No redshift, binary decomposition, correlated calibration error or parameter confidence interval is modeled.

## Validation boundary

The offline engineering suite uses synthetic irregular times, spectra and filters to exercise LS recovery, folding, fixed comparison stars, mask handling, AB conversion, Synphot convolution, F99, grid scoring and error paths. It does not validate real stellar models. The read-only dual smoke run has only two or four exposures per band. The one-day fold is a display test, not a measured period. No observational response curves or stellar library were supplied for that run. Scientific thresholds, crowding, absolute calibration and physical interpretation require independent review.