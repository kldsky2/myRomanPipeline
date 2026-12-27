"""Offline, exposure-keyed Roman L4 matching and optional pair competition."""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from astropy.coordinates import SkyCoord

from phot_compare import assess, pair_indices
from phot_official import COLUMNS, lookup


MODES = {'centroid': ('ra', 'dec'), 'psf': ('ra_psf', 'dec_psf')}
RADII = (.10, .05)


def original(path, file, band):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as pf:
        meta = pf.metadata.metadata or {}
        checks = {'image.filename': file.replace('_cal.', '_uncal.'),
                  'instrument.detector': file.split('_')[-3].upper(),
                  'instrument.optical_element': band}
        for key, expected in checks.items():
            if meta.get(('roman.meta.'+key).encode(), b'').decode().upper() != expected.upper():
                raise ValueError('Parent mismatch: '+key)
        for col in ('psf_flux', 'psf_flux_err'):
            if f'name: {col}, unit: nJy'.encode() not in meta.get(b'table_meta_yaml', b''):
                raise ValueError('Unverified nJy: '+col)
        tab = pf.read(columns=COLUMNS+list(MODES['psf'])).to_pandas()
    if set(COLUMNS)-set(tab) or tab.label.isna().any() or not tab.label.is_unique:
        raise ValueError('Missing reference fields or invalid labels')
    return tab


def valid(tab, x, y):
    return tab[x].between(0, 360, inclusive='left') & tab[y].between(-90, 90)


def match_frame(c, tab, mode, radius):
    x, y = MODES[mode]
    good = valid(c, 'ra', 'dec')
    left = c[good]
    sky = SkyCoord(left.ra, left.dec, unit='deg')
    state = 'ok'
    pairs, a, b = {}, {}, {}
    invalid = None
    if tab is None:
        state = 'no_reference'
    elif not {x, y} <= set(tab):
        state = 'missing_coordinates'
    else:
        use = valid(tab, x, y)
        invalid = int((~use).sum())
        if len(tab) and not use.any():
            state = 'invalid_coordinates'
        # Declination alone gives a safe bound even across the RA seam.
        sub = tab[use & tab[y].between(left.dec.min()-.001, left.dec.max()+.001)]
        pairs, a, b = pair_indices(sky, SkyCoord(sub[x], sub[y], unit='deg'), radius)
    rows = []
    for i, source in enumerate(left.to_dict('records')):
        j, distance = pairs.get(i, (None, np.nan))
        ref = sub.iloc[j].to_dict() if j is not None else None
        nl, nr = len(a.get(i, [])), len(b.get(j, []))
        ambiguous = max(nl, nr)>1 or (ref is None and nl>0)
        code, strict, ratio = assess(source, ref, ambiguous, state=='ok', .20)
        status = state if state!='ok' else ('mutual' if ref else 'conflict' if nl else 'unmatched')
        row = dict(source, status=status, n_official=nl, n_crowd=nr, ambiguous=ambiguous,
                   sep_arcsec=distance, strict=strict, ratio=ratio, class_code=code)
        if ref:
            row.update(official_ra=ref.pop('ra'), official_dec=ref.pop('dec'))
            row.update(ref)
            row['label'] = str(sub.label.iloc[j])
        rows.append(row)
    for source in c[~good].to_dict('records'):
        rows.append(dict(source, status='invalid_source', strict=False, class_code='E'))
    result = pd.DataFrame(rows).rename(columns={'ra':'crowd_ra','dec':'crowd_dec'})
    return result.assign(estimator=mode, radius_arcsec=radius, invalid_reference=invalid)


def compete(path, c, summary, ids):
    """Refit two cached templates, freezing the rest of the original model."""
    from phot_crowd import _area, _stamp
    pair = c.set_index('source_id').loc[list(ids)]
    if not pair.flag.eq('OK').all() or not np.isfinite(pair.flux_njy).all():
        raise ValueError('Unusable pair')
    center = SkyCoord(summary['ra'], summary['dec'], unit='deg')
    dx, dy = center.spherical_offsets_to(SkyCoord(pair.ra, pair.dec, unit='deg'))
    pos = np.column_stack((dx.arcsec, dy.arcsec))
    with np.load(path, allow_pickle=False) as z:
        f = SimpleNamespace(data=z['obs'], ps=z['psf'], coef=z['coef'], shift=z['shift'])
        factor = float(z['conv'])*1e15*_area(f, pos)
        if not np.all(np.isfinite(factor) & (factor>0)):
            raise ValueError('Invalid local flux conversion')
        design = _stamp(f, pos).toarray()/factor
        residual = (f.data-z['model']).ravel()
        err = z['err'].ravel()
        use = z['valid'].ravel() & (design>0).any(axis=1) & np.isfinite(err) & (err>0)
    flux = pair.flux_njy.to_numpy()
    matrix = design[use]/err[use,None]
    data = residual[use]/err[use]+matrix@flux
    if len(data)<3 or not np.isfinite(data).all() or np.linalg.matrix_rank(matrix)!=2:
        raise ValueError('Invalid pixels or degenerate pair')
    both = np.linalg.lstsq(matrix, data, rcond=None)[0]
    one = np.linalg.lstsq(matrix[:,:1], data, rcond=None)[0]
    full = np.sum((data-matrix@both)**2)
    drop = np.sum((data-matrix[:,:1]@one)**2)
    return dict(status='ok', pixels=len(data), original_njy=flux[0], original_neighbor_njy=flux[1], both_njy=both[0],
                neighbor_njy=both[1], removed_njy=one[0], shift_njy=one[0]-both[0],
                wrss_both=full, wrss_removed=drop, delta_wrss=drop-full)


def audit(run, l4, out, competition=None):
    summary = json.loads((run/'summary.json').read_text())
    frames = pd.read_csv(run/'inputs.csv')[['file','band']]
    crowd = pd.read_csv(run/'crowdscope/photometry.csv')
    for file, band in frames.itertuples(index=False):
        if (not re.fullmatch(r'r[0-9]{19}_[0-9]{4}_wfi[0-9]{2}_f[0-9]{3}_cal[.]asdf', str(file))
                or file.split('_')[-2].upper()!=band):
            raise ValueError('Invalid exposure or band')
    if (summary['method']!='dual' or frames.empty or frames.file.duplicated().any()
            or crowd.empty or crowd.source_id.isna().any() or crowd.duplicated(['file','source_id']).any()
            or len(crowd)!=len(frames)*crowd.source_id.nunique()
            or set(zip(frames.file,frames.band)) != set(zip(crowd.file,crowd.band))):
        raise ValueError('Expected unique dual exposures and source measurements')
    if competition and (len(set(competition))!=2 or not set(competition)<=set(crowd.source_id)):
        raise ValueError('Specify two distinct known source IDs')
    if any(out.resolve().is_relative_to(p.resolve()) for p in (run,l4)):
        raise ValueError('Keep output outside input trees')
    if summary.get('status') not in ('COMPLETE','PARTIAL'):
        raise ValueError('Unfinished photometry run')
    if summary.get('science_hash'):
        from phot_report import fingerprint
        if summary['science_hash'] != fingerprint(run):
            raise ValueError('Science input fingerprint changed')
    products = lookup(frames.file, l4)
    out.mkdir(parents=True, exist_ok=False)
    coverage, results, fits = [], [], []
    for file, band in frames.itertuples(index=False):
        c = crowd[crowd.file==file]
        name = file.replace('_cal.asdf','_cat.parquet')
        tab = None
        status, reason = 'missing', ''
        if name in products:
            try:
                tab = original(products[name], file, band)
                status = 'archive'
            except (ValueError, OSError, KeyError) as exc:
                status, reason = 'rejected', str(exc)
        coverage.append(dict(file=file, band=band, product=name, status=status, reason=reason,
                             rows=None if tab is None else len(tab)))
        for mode in MODES:
            for radius in RADII:
                results.append(match_frame(c, tab, mode, radius))
        if competition:
            try:
                fit = compete(run/'crowdscope'/(Path(file).stem+'.npz'), c, summary, competition)
            except (KeyError, ValueError, OSError, ImportError, np.linalg.LinAlgError) as exc:
                fit = dict(status='unavailable', reason=str(exc))
            fits.append(dict(file=file, band=band, target=competition[0], removed=competition[1], **fit))
    if fits:
        pd.DataFrame(fits).to_csv(out/'competition.csv', index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv', index=False)
    m = pd.concat(results, ignore_index=True)
    for col in ['official_ra','official_dec','ra_psf','dec_psf','ratio','sep_arcsec',*COLUMNS]:
        if col not in m and col not in ('ra','dec'):
            m[col] = np.nan
    keys = ['file','band','source_id','radius_arcsec']
    cols = ['status','label','sep_arcsec','strict']
    wide = m.set_index(keys+['estimator'])[cols].unstack()
    wide.columns = [mode+'_'+key for key,mode in wide.columns]
    ok = ['mutual','conflict','unmatched']
    compare = wide.centroid_status.isin(ok) & wide.psf_status.isin(ok)
    wide['changed'] = (wide.centroid_label.fillna('')!=wide.psf_label.fillna('')).where(compare)
    wide['strict_changed'] = (wide.centroid_strict!=wide.psf_strict).where(compare)
    wide.to_csv(out/'sensitivity.csv')
    m.to_csv(out/'matches.csv', index=False)
    data = m.assign(mutual=m.status=='mutual', available=m.status.isin(ok))
    for extra, name in [(['band'],'by_band'), ([], 'statistics')]:
        stats = data.groupby(extra+['estimator','radius_arcsec']).agg(
            rows=('file','size'), available=('available','sum'), mutual=('mutual','sum'),
            strict=('strict','sum'), median_ratio=('ratio','median'))
        stats.to_csv(out/(name+'.csv'))
    print(stats.to_string())
    print('Reference frames:', pd.DataFrame(coverage).status.value_counts().to_dict())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','l4','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--competition', nargs=2, metavar=('TARGET','REMOVE'))
    audit(**vars(parser.parse_args(argv)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())