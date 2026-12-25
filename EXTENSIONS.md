# Roman WFI analysis extensions

Use `R="$HOME/myRomanPipeline/roman.py"` on Nexus. Run from a target directory; replace example inputs and use fresh outputs. Run `python "$R" STAGE --help` first. Scripts use the invoking interpreter; install nothing automatically. Use trusted files only. Do not infer success from output existence: check exit codes, summaries, coverage, units and quality flags. Preserve existing products. Optional adapters require compatible software, data and services; a CLI help test is not a scientific validation.

## Archive, field and atlas

```sh
python "$R" archive --batch targets.csv --out inventories
python "$R" archive --manifest inventories/target_00001.json --pid 123 --detector WFI01 --start 60310 --timeline times.csv --overview sky.png --footprints area.reg --plan
python "$R" catalog --sources targets.csv --local reference.csv --radius .15 --out pairs
python "$R" cutout image.fits 100 -20 --size 101 --grid --ellipse .6 .2 45 --out stamp.fits --png finder.png
python "$R" viewer a.fits b.fits --catalog phot_all/catalog.csv --photometry phot_all/photometry.csv --source S0001 --out atlas.html
```

`--batch` contacts the archive for every row (`id,ra,dec`), metadata only. `--targets` instead tests a fixed manifest, not every observation of every position. A filtered-out missing field is not evidence of no coverage. External `catalog --online` queries are opt-in. FITS and ASDF crops are trimmed, not padded. Check WCSERR and BADMASK. Half-precision floating arrays are losslessly promoted to float32. Local HTML embeds the tables; treat it as private. Use full catalogs for legacy ranks. See [imaging](IMAGING.md) and [field analysis](FIELD.md).

## Calibration, point sources and PSFs

```sh
python "$R" detector ramp raw.asdf --pixel 200 100 --out ramp.json --pdf ramp.pdf
python "$R" detector audit cal.asdf --out audit.json
python "$R" phot 100 -20 --local ./L2 --method crowdscope --bright-check --out trial
python "$R" psf generate --data "$STPSF_PATH" --filter F158 --detector WFI01 --grid 3 --out optics
python "$R" forced cal.asdf sky.csv --psf optics/psf_004.fits --out measurements.json
python "$R" forced cal.asdf sky.csv --official --cache "$CRDS_PATH" --context "$CRDS_CONTEXT" --out official
python "$R" inject cal.asdf blanks.csv --psf optics/psf_004.fits --flux 2 10 50 --dao-fwhm 2 --out trials.json
```

`phot --psf-audit` exports actual training IDs by rank, detector coordinates, centroid offsets, peak S/N and moment radius. `--psf-min-sn 12 --psf-exclude 90 --psf-max-stars 900` are defaults. Keep the legacy sampling and window fixed. `--bright-check` trains two extra templates: all eligible training stars vs the highest peak-S/N third, holding out every fifth ranked star in both cases. At least 16 bright training and four bright validation stars are required. Compare normalized residual norms with fixed internal centroids and a fitted amplitude. This is a stamp test, not a deblended refit or proof of improved astrophysical fluxes. Results under `crowdscope/training/` never replace production templates. `--no-figures` suppresses the training images too.

`psf generate` supports --micron or --spectral-type (local PHOENIX). Examine grid/delta PDFs and verify detector, orientation, IPC, position and source spectrum. The example center grid element is not automatically appropriate. Use CSV `id,x,y` (zero based) or `id,ra,dec` (ICRS degrees for WFI L2). Local `forced` is a fixed-centroid fit, with explicit aperture and PSF fractions for physical totals. Official mode uses only `id,ra,dec`, an existing CRDS cache and RomanCal TimeDomainCatalogStep; join its integer IDs through `result.json` (one based). No fallback. Do not mix local stamp counts with official flux densities. `inject --dao-fwhm` adds local DAOStarFinder recovery and blank counts. This is not full-field completeness or a false-alarm probability. No new shot noise is added in stamp trials. Read [detector and photometry assumptions](SCIENCE.md).

## Time series, spectra and stellar models

```sh
python "$R" timing --run phot_all --reference l4 --sources S0001 S0002 --out timing
python "$R" sed --run phot_all --reference l4 --sources S0001 --colors F106 F129 F158 --out colors
python "$R" difference 100 -20 --reference ref.fits --epochs e1.fits e2.fits --fwhm 2 --animate --out differences
python "$R" spectra grism.fits trace.csv --width 5 --optimal --out extracted
python "$R" shape 100 -20 --image galaxy.fits --out morphology
```

Only select --reference if present; omit it for single-branch runs. Use same-band registered FITS on one photometric scale for differences. Time stamps are exposure starts, not barycentric times. Period scans are exploratory; sparse windows can have no power estimates. See [timing and SED](STARS.md) and [field analysis](FIELD.md). For an optional stellar distance profile add `--spectrum star=absolute.csv --absolute-10pc --distance-grid 0 .1 .2 --pairs` with a measured `--passband BAND=CSV` for **every** band. Spectra must be intrinsic nJy at 10 pc, not normalized shape templates. Pairs are sums at one distance, with F99 extinction. Inspect all rows in distance_grid.csv; at least three valid bands, positive distance scale, no prior, uncertainty interval or binary classification. The main SED uses its own fixed screen. Red arrows indicate the specified reddening in color diagrams.

`spectra` uses Specreduce on an already rectified, sky-subtracted FITS SCI and ERR stamp plus an increasing `wavelength_um,y` CSV, one trace row per dispersion column. Box errors assume uncorrelated pixels. Horne uncertainties can be unavailable (NaN); no trace calibration, contamination correction or conversion of counts to flux density. `shape` fits the observed image, not shear.

## Planning and simulations (optional)

```sh
python "$R" planning visibility 100 -20 --module ./rtvt_standalone.py --start 2027-01-01 --days 365 --all-sky --out visibility
python "$R" planning grid --grid predictions.csv --mag 24 --out sensitivity
python "$R" planning etc --config imaging.json --goal 10 --max-nexp 12 --out etc
python "$R" planning simulate 100 -20 --band F158 --sca 1 --ma 1018 --seed 7 --date 2027-01-01 --catalog scene.ecsv --out simulation
python "$R" planning add_l2 cal.asdf --gain 2 --seed 7 --catalog injected.ecsv --out injected
```

`--module` runs **trusted Python code** from STScI roman_notebooks. Use the target_visibility_tool helper with its dependencies; daily windows are sampled geometry, not scheduled visits. Optional `planning background RA DEC --module ./rbt.py --wave 1.58 --allow-network --out bg` uses the background_visualization_tool helper, its local reference files and remote data (microns). `grid` requires filter,magnitude,sn columns from one configuration; interpolates only within range. `etc` needs Pandeia and its reference tree, and stops at the first passing integer number of exposures; inspect the warnings. `simulate` and `add_l2` need RomanISim-compatible catalogs, CRDS, and local PSFs. Use a calibrated gain, not the illustrative number. These are optional integration paths, not acceptance of an observatory configuration.

For interactive Nexus use, put the repository on sys.path and call `from roman_widgets import open_tool` then `open_tool('guiding', '/path/to/guiding_diagnostics_dashboard', allow_network=True)`. Other choices: `visibility`, `background`, `rist`. Run one per fresh kernel with matching helpers and resources. This executes scripts and may load pickle data or start a server; use only trusted official files. No wildcard origin or automatic installations are configured by the pipeline.

## Validation

From the repository root run `python -B -m unittest discover -s . -p 'test*.py' -v`. `roman.py test` is the original baseline suite. Core astronomy libraries include NumPy, SciPy, pandas, Astropy, Photutils, ASDF, GWCS, Matplotlib and Pillow. Extension-specific dependencies include roman_datamodels, RomanCal, Synphot, dust_extinction, Specreduce, STPSF, Pandeia, RomanISim, astroquery, PyVO, Bokeh and Jupyter. Inspect skips. Official calibration, optical simulation, telemetry, remote catalogs and full simulation runs need separate validation on the target system. No upstream source modifications are required.
