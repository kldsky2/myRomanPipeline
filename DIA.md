# Target-centred local difference imaging (RAP02 / RAP03)

These are analysis stages, not Roman product levels. All results are exploratory. For published RAPID products use [rapid](RAPID.md); the older aligned-FITS `difference RA DEC` command is unchanged.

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

- `candidates.csv`: per-exposure local maxima of absolute empirical score in a 5x5 window, including both signs; integer grid peaks and sky coordinates, not subpixel fits or confirmed objects. No linking across epochs. `forced.csv`: fixed central PSF coefficient with fitted constant, withheld on incomplete PSF support. `scatter_njy` is the robust field MAD scaled to Gaussian sigma, **not** a calibrated per-source uncertainty. Score is not a detection significance. Same reference induces covariance between epochs.
- `--crowd` requires one unambiguous source ID within radius in arcseconds, same filenames and filter, OK flags and finite positive errors. Compare against the same unweighted reference mean. Formal independent-error propagation does not model blending or shared noise. Missing/ambiguous comparisons do not suppress the DIA table. Inspect run.json for comparison status, images.pdf for residuals, lightcurve.pdf for signed flux. A populated table is not science acceptance.
- Acceptance on real data requires independent controls, subpixel and PSF variation tests, empirical false-positive and recovery curves, and matching against the same upstream products. No automatic downloads or alert publication.