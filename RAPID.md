# RAPID Rally product reader

This stage reads **existing** IPAC RAPID products. It does not run SFFT, ZOGY, reference building or a forced fit. `difference` remains a separate aligned-FITS tool. The managed upstream production pipeline is not a two-L2 command.

Source: [RAPID Quickstart](https://roman-rapid.readthedocs.io/en/latest/quickstart.html), [RAPID Team Rally tutorial](https://doi.org/10.5281/zenodo.25083225), [reader](https://github.com/Caltech-IPAC/rapid/tree/03b3e75f85e179c72468bae7f760daa2fb9da7a8/rapid_alert_packet). Cell numbers count all cells from 1. Both notebooks 4–10: use a local Rally index; sort the filtered rows themselves, not indices into an unfiltered table. Image notebook 14–26: use the registered reference in `difference_dir/diff`, not the original reference stack. Alert notebook 12–35: call `Schema.retrieve_alerts` and `read_cutout` directly; retain signed difference fluxes.

Use Python >=3.11, numpy, pandas, astropy, matplotlib and pyarrow. Remote mode requires s3fs. For alerts install the upstream reader in a dedicated environment:

```sh
python -m pip install s3fs 'git+https://github.com/Caltech-IPAC/rapid@03b3e75f85e179c72468bae7f760daa2fb9da7a8#subdirectory=rapid_alert_packet'
```

Run from the directory with `rally_kepler.csv`; use the main local checkout. Use new output directories. Only `--remote` reads the public bucket; large compressed files can transfer in full. No local product cache is created by this stage.

```sh
python ~/soft/myRomanPipeline/roman.py rapid plan 294.525417 46.209622 --index rally_kepler.csv --band F062 --out idx
# Optional remote reads, one selected row per invocation:
python ~/soft/myRomanPipeline/roman.py rapid images 294.525417 46.209622 --index rally_kepler.csv --band F062 --rank 1 --remote --out triplet
python ~/soft/myRomanPipeline/roman.py rapid alert 294.525417 46.209622 --index rally_kepler.csv --band F062 --rank 1 --remote --radius 1 --out packet
# Offline alternatives: a directory containing diff/ and xsources.parquet, or a single packet:
python ~/soft/myRomanPipeline/roman.py rapid images 294.525417 46.209622 --local ./difference/389935/1 --out local_images
python ~/soft/myRomanPipeline/roman.py rapid alert 294.525417 46.209622 --local ./4047278-4-5.avro --radius 1 --out local_alert
```

- `plan` prints JSON; `--out` adds run.json and candidates.csv. The center cut (<0.05 deg by default) can miss edge sources. This is neither a footprint search nor proof of a detection. Rank starts at 1, row0 is zero-based. Confirm the same L2 stem in both runs.
- `images`: images.pdf/png (native pixels, independent scaling, symmetric signed difference), xsources.csv and run.json. Cyan/red indicate positive/negative sources. The default `--origin 1` follows the Matplotlib example; check against WCS before interpreting offsets. Green plus only with celestial difference WCS; null target_xy0 means unverified. No DQ or photometric acceptance implied. Local mode assumes matched files from the same job.
- `alert`: closest detection within radius (arcsec), not a confirmed association. Check matches, source ID, reliability, flags and reference dates in run.json and metadata.json. Optional associations are preserved. Cutouts only when all three exist. lightcurve.csv/pdf/png use packet history only; different bands are separate, forced and detected points may overlap and are not independent. Nonpositive fluxes are retained without AB magnitudes. Error validity is not a scientific quality cut. No match returns nonzero, not an upper limit.
- The original interactive Pixel Clarity UI and live Kafka are not embedded. Test with `python -B -m unittest discover -s ~/soft/myRomanPipeline -p test_rapid.py -v`. The Avro fixture tests container decoding, not the whole production schema.