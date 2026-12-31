"""Read-only L4 overlays for cached target stamps; no image or network access."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

import phot_official
import roman_coord


COLUMNS = 'id band file status catalog x y ra dec source_id source_row reason'.split()


def _sources(cat, name):
    # A relative basename selects read_l4's metadata-only parent check. An
    # absolute Photometry.file would make the reader open the original image.
    table = phot_official.read_l4(cat, Path(name), {})
    if table.label.isna().any() or not table.label.is_unique:
        raise ValueError('Invalid L4 labels')
    valid = table.ra.between(0, 360, inclusive='left') & table.dec.between(-90, 90)
    if len(table) and not valid.any():
        raise ValueError('No valid L4 coordinates')
    rows = np.flatnonzero(valid.to_numpy(dtype=bool, na_value=False))
    sources = table.iloc[rows]
    return rows, sources, SkyCoord(sources.ra.to_numpy(), sources.dec.to_numpy(), unit='deg')


def project(l4: Path, out: Path) -> pd.DataFrame:
    """Return one row per visible centroid or one status row per empty frame.

    source_id is the exposure-local L4 label; source_row is the zero-based
    Parquet row before filtering. OK describes projection, not photometry.
    The footprint includes the outer half pixels, independent of the DQ mask.
    """
    run = json.loads((out/'run.json').read_text(encoding='utf8'))
    size, scale = run['stamp_size'], float(run['stamp_arcsec_per_pixel'])
    if not isinstance(size, int) or size <= 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid stamp geometry')
    mid = (size-1)/2
    candidates = pd.read_csv(out/'Candidates.csv', dtype=str, keep_default_na=False)
    centers = {r.id: SkyCoord(float(r.ra), float(r.dec), unit='deg')
               for r in candidates.itertuples()}
    if len(centers) != len(candidates):
        raise ValueError('Duplicate candidate ID')
    phot = pd.read_csv(out/'Photometry.csv', dtype=str, keep_default_na=False)
    found = phot_official.lookup(phot.file.unique(), l4, optional=True)
    records = []
    for file, group in phot.groupby('file', sort=False):
        name = Path(file).name
        product = name.replace('_cal.asdf', '_cat.parquet')
        cat = found.get(product)
        data = None
        error = ''
        for r in group.itertuples():
            base = dict(id=r.id, band=r.band, file=file, catalog=str(cat) if cat else '',
                        reason='', order=r.Index)
            stamp = Path(r.stamp)
            if (not r.stamp or stamp.is_absolute() or '..' in stamp.parts or
                    stamp.suffix != '.npy' or not (out/stamp).is_file()):
                records.append(dict(base, status='NO_STAMP'))
                continue
            detector = getattr(r, 'detector', '')
            if (roman_coord.band(name, 2) != r.band or
                    (detector and detector.lower() != name.split('_')[-3].lower())):
                records.append(dict(base, status='MISMATCH', reason='Frame identity mismatch'))
                continue
            if cat is None:
                records.append(dict(base, status='AMBIGUOUS' if product in found else 'NO_MATCH'))
                continue
            if data is None and not error:
                try:
                    data = _sources(cat, name)
                except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
                    error = f'{type(exc).__name__}: {exc}'
            if error:
                records.append(dict(base, status='CATALOG_ERROR', reason=error))
                continue
            rows, sources, sky = data
            east, north = centers[r.id].spherical_offsets_to(sky)
            x, y = mid-east.arcsec/scale, mid+north.arcsec/scale
            inside = np.flatnonzero((x >= -.5) & (x < size-.5) & (y >= -.5) & (y < size-.5))
            if not len(inside):
                records.append(dict(base, status='NO_SOURCE'))
            for i in inside:
                records.append(dict(base, status='OK', x=x[i], y=y[i], ra=sources.ra.iat[i],
                                    dec=sources.dec.iat[i], source_id=str(sources.label.iat[i]),
                                    source_row=rows[i]))
    # Grouping avoids rereading catalogs; restore the original frame order.
    records.sort(key=lambda row: row['order'])
    result = pd.DataFrame.from_records(records, columns=COLUMNS)
    result['source_row'] = result.source_row.astype('Int64')
    return result.astype(dict.fromkeys(['x', 'y', 'ra', 'dec'], float))
