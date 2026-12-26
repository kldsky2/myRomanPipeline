"""Match ICRS coordinates against local CSV or explicitly query PS1 DR2."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, search_around_sky
import roman_coord as coord

TAP = 'https://mast.stsci.edu/vo-tap/api/v0.1/mast_catalogs/'


def positions(rows, columns):
    ra, dec = columns
    xy = [(coord.coordinate_float(r[ra]), coord.coordinate_float(r[dec])) for r in rows]
    if not all(0 <= x < 360 and -90 <= y <= 90 for x, y in xy):
        raise ValueError('Invalid ICRS degrees')
    return SkyCoord([x for x, _ in xy], [y for _, y in xy], unit='deg')


def load(path, columns):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not set(columns) <= set(names):
            raise ValueError(f'Expected unique CSV headers including {columns}')
        rows = list(reader)
        if any(None in r or None in r.values() for r in rows):
            raise ValueError('Ragged CSV')
    return rows, positions(rows, columns)


def matches(targets, external, radius):
    """All cone pairs; never break ties or silently assign shared objects."""
    if not 0 < radius <= 648000:
        raise ValueError('Invalid radius in arcsec')
    groups = defaultdict(list)
    reverse = Counter()
    if len(external) and len(targets):
        ii, jj, sep, _ = search_around_sky(targets, external, radius*u.arcsec)
        for i, j, d in zip(ii, jj, sep.arcsec):
            groups[i].append((d, j))
            reverse[j] += 1
    for i, t in enumerate(targets):
        pairs = sorted(groups[i])
        prefix = [i+1, t.ra.deg, t.dec.deg, len(pairs)]
        if not pairs:
            yield prefix + ['', '', '', '', 0, 'UNMATCHED']
        for d, j in pairs:
            status = 'AMBIGUOUS' if len(pairs) > 1 or reverse[j] > 1 else 'UNIQUE'
            yield prefix + [j+1, external[j].ra.deg, external[j].dec.deg, d, reverse[j], status]


def query(service, center, radius):
    if not 0 < radius <= 1800:
        raise ValueError('Remote radius must be in (0, 1800] arcsec')
    if service == 'astroquery':
        from astroquery.mast import Catalogs
        table = Catalogs.query_region(center, radius=radius*u.arcsec, catalog='panstarrs',
                                      data_release='dr2', table='mean')
    elif service == 'tap':
        import pyvo
        sql = ("SELECT objid, ramean, decmean FROM mean_object WHERE "
               "CONTAINS(POINT('ICRS',ramean,decmean),"
               f"CIRCLE('ICRS',{float(center.ra.deg)},{float(center.dec.deg)},{radius/3600}))=1")
        table = pyvo.dal.TAPService(TAP).search(sql).to_table()
    else:
        raise ValueError('Explicit remote service required')
    names = {k.lower(): k for k in table.colnames}
    return [{k: str(row[names[k]]) for k in ('objid', 'ramean', 'decmean')} for row in table]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('ra', nargs='?', type=coord.coordinate_float)
    p.add_argument('dec', nargs='?', type=coord.coordinate_float)
    p.add_argument('--sources', help='Target CSV instead of RA DEC')
    p.add_argument('--source-cols', nargs=2, default=['ra', 'dec'])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--local', help='External CSV')
    g.add_argument('--online', choices=['astroquery', 'tap'], help='Single target only; contacts MAST')
    p.add_argument('--cols', nargs=2, help='External CSV RA DEC column names')
    p.add_argument('--radius', type=float, default=1., help='Arcsec')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.sources:
        if a.ra is not None or a.online:
            p.error('--sources needs local mode without positional coordinates')
        _, targets = load(a.sources, a.source_cols)
    else:
        if a.dec is None:
            p.error('Provide RA DEC or --sources')
        targets = positions([vars(a)], ('ra', 'dec'))
    if not len(targets) or not 0 < a.radius <= 648000 or (a.online and a.cols):
        p.error('Check target count, radius and local-only --cols')
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    if a.online:
        rows = query(a.online, targets[0], a.radius)
        external = positions(rows, ('ramean', 'decmean'))
    else:
        _, external = load(a.local, a.cols or ['ra', 'dec'])
    out.mkdir(parents=True)
    if a.online:
        with (out/'external.csv').open('x', newline='') as f:
            writer = csv.DictWriter(f, ['objid', 'ramean', 'decmean'])
            writer.writeheader()
            writer.writerows(rows)
    with (out/'matches.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('target_row ra_deg dec_deg candidates external_row external_ra_deg external_dec_deg separation_arcsec targets_per_external status'.split())
        writer.writerows(matches(targets, external, a.radius))
    (out/'run.json').write_text(json.dumps(dict(args=vars(a), cwd=str(Path.cwd()), targets=len(targets),
                                                external=len(external)), indent=2))


if __name__ == '__main__':
    main()