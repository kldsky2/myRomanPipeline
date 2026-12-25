# Roman imaging and archive replay

Run from the source directory. Each module exposes `main(argv=None)`; pass tokens without the command name. Use the existing astronomy environment. No downloads or services are required for these examples. All examples use synthetic engineering data, not Roman observations. Use a fresh directory for each run; outputs are exclusive, not a transaction across files.

    python -B -m unittest test_imaging_ext test_rwfi_offline.Offline.test_archive_inventory
    python -B -c "from test_imaging_ext import fixtures, Path; p=Path('./demo'); p.mkdir(parents=True); fixtures(p)"
    cd ./demo
    python -B ../roman_archive.py --manifest inventory.json --targets targets.csv --pid 123 --visit V1 --detector WFI01 --start 60310 --end 2024-01-01 --timeline times.csv --footprints sky.reg --overview sky.png --catalog external.csv --radius 1 --matches pairs.csv
    python -B ../roman_cutout.py a.fits 10 -20 --size 11 --out stamp.fits
    python -B ../roman_cutout.py b.asdf 10 -20 --size 21 --out other.fits --png other.png --grid --ellipse 4 2 30
    python -B ../roman_viewer.py a.fits b.asdf --catalog cat.csv --photometry phot.csv --source S0001 --size 21 --out atlas.html

## Archive

`load(doc)`, `freeze(result)`, `save(doc, path)` and product/cache IDs retain schema 1. `observation(parent_key, parent)` normalizes parent fields before WFI then CAOM index fields. PID uses pid/program_id/program/proposal_id or the first five digits of a standard r + 19-digit dataset name. Use `--parent` for literal dataset IDs, `--pid` for program numbers. Multiple values within an option are alternatives. Band, visit, detector, PID, target coverage and inclusive UTC exposure start bounds (ISO or MJD) must hold on the same parent. Missing fields do not satisfy a requested predicate. Shared products are selected once; paths retain all original bands. A plan with zero matches in a nonempty inventory returns 1. The legacy positional RA DEC mode queries remote metadata; for offline use always supply `--manifest`, never `--download`.

`positions(path)` reads UTF-8 CSV with ra,dec in ICRS degrees and unique id (alternatives: source_id, name, one-based row). `--targets` tests these points against existing circle/polygon footprints using coord.inside; it cannot recover missing archive coverage. `--timeline` lists selected product parents sorted by MJD, unknown last, with pipe-separated target IDs. `--footprints` writes DS9 ICRS regions. `--overview` plots known exposure starts and an illustrative wrapped RA/Dec outline, not projected areas or future visibility. `crossmatch(targets, catalog, radius)` returns all pairs within an arcsecond radius using Astropy spherical search, independent of product filtering. Without targets the frozen position is used. No epoch propagation, remote query or counterpart classification.

## Cutouts

`cutout(path, ra, dec, size=101, tolerance=0.01)` returns a detached FITS HDUList. `preview(hdus, path, ellipse=None, grid=False)` writes a PNG; ellipse parameters are semi-major and semi-minor axes in arcsec, then PA east of north in degrees. The marks never change science data.

Inputs: 2-D FITS SCI or primary image with celestial WCS on that HDU; or ASDF roman/data and roman/meta/wcs (also root data with meta/wcs or wcs). Requires a high-level celestial WCS. Use single science images, not multi-chip EXTVER groups, ramps, lookup distortions or external ASDF blocks. Use trusted local files. Cutout2D trims at edges; outside centers fail. XORIGIN/YORIGIN are zero-based input offsets. FITS WCS is sliced; non-FITS GWCS is approximated with Astropy TAN-SIP degree 2 on up to 12 by 12 samples, at least four pixels per axis. Every output pixel center is compared with the input transform after FITS header serialization. WCSERR is the peak separation in arcsec; failures above `--tolerance` or nonfinite errors abort. This is not lossless GWCS storage or a subpixel accuracy guarantee.

Read SCI by name, not from the empty primary. Aligned ERR, DQ, MASK, WHT, WEIGHT, VAR_POISSON, VAR_RNOISE and VAR_FLAT are copied when present, with available BUNIT. No flux conversion or interpolation. Boolean masks become bytes. BADMASK is a conservative display flag for nonfinite SCI/ERR, any DQ/MASK bit, or nonpositive/nonfinite weights. It is not a mission quality recommendation. The CLI adds FITS checksums. PARENT records the basename, not full calibration lineage.

## Viewer

`candidates(catalog, photometry=None)` returns candidate records and a shared ID lookup. `build(images, catalog, out, photometry=None, source=None, size=201, center=None)` writes standalone HTML and returns its embedded payload. Use the project's catalog.csv (ra,dec and rank_id S digits and/or source_id C digits) and optionally photometry.csv from the same run. IDs are exact, not recomputed. Unmatched measurements are omitted and conflicting joins fail. The report shows all catalog columns and linked measurement rows, including uncertainties and flags as supplied. The HTML embeds these data; keep it local.

Open the HTML in a browser. Click thumbnails or Previous/Next, toggle Blink, switch native/sky alignment, hide markers, or select a candidate by marker or S/C menu. Initial center is the selected candidate or first row unless `--center RA DEC` is supplied. All exposures must contain this center. Switching candidates updates the report and highlight within the fixed field, not the center. Native means unresampled stamps; sky mode uses nearest neighbors on the first stamp grid. Black includes uncovered pixels. Stretch varies by frame; do not infer flux changes from display brightness.

## Verification scope

Reference workflows: Nexus roman_cutouts, data_visualization, jdaviz_data_visualization, footprint_visualization and catalog_database_access. Used unmodified Astropy 7.1.0, ASDF 4.3.0, GWCS 0.24.0, NumPy 1.26.4, Matplotlib 3.9.2 and Pillow 11.3.0. astrocut and roman_datamodels were absent. Tested legacy replay, shared-parent filtering, UTC bounds, RA wrap, a trimmed edge, invalid targets, 32-bit DQ, mask/NaN, FITS checksums and WCS, a synthetic mirrored GWCS, both ID types and escaped HTML. Headless Chrome exercised blink, frame changes, alignment mode, markers and report switching. No live archive, real tagged Roman ASDF, science calibration, large-field performance or photometric validation was tested.