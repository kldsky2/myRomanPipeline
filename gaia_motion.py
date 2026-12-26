"""Offline Gaia reference positions for stcal, not a Roman ephemeris."""
from numbers import Real

import numpy as np
from astropy import units as u
from astropy.coordinates import (CartesianRepresentation, UnitSphericalRepresentation,
                                 get_body_barycentric)
from astropy.table import Table
from astropy.time import Time
from astropy.utils import iers


_ZERO_FLAGS = {'dr3': ('duplicated_source', 'non_single_star'),
               'dr4': ('blended', 'unreliable_astrometry')}


def _values(table, name, unit=None):
    col = table[name]
    if col.ndim != 1:
        raise ValueError(f'{name} must contain scalar values')
    mask = np.ma.getmaskarray(col)
    if unit is None:
        return np.asarray(col), mask
    if col.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be numeric')
    values = np.array(col, dtype=float, copy=True)
    values[mask] = np.nan
    if getattr(col, 'unit', None) is not None:
        values = u.Unit(col.unit).to(unit, values)
    return values


def _clear(table, name):
    values, masked = _values(table, name)
    if values.dtype.kind in 'biuf':
        return ~masked & (values == 0)
    # TAP CSV may encode booleans as strings. Unknown is not false.
    return ~masked & np.isin(np.char.lower(values.astype(str)), ['false', '0'])


def propagate(table, release, epoch, *, max_ruwe=None, parallax=True, clean=False):
    """Return a new Table and mutually exclusive first-rejection counts.

    Input: single-release Gaia columns, degrees, TCB Julian years, mas/yr
    (pmra includes cos(dec)), mas and km/s. RA/DEC alone are updated to
    exposure start; other columns describe the original catalog solution.
    Reject every occurrence of ambiguous IDs. Missing PM is never zero.

    clean is a local veto, not an official selection or proof of singleness:
    DR3 requires no duplicate or NSS flag; DR4 requires unblended, reliable
    all_source_astrometry. RUWE is an independent positive inclusive ceiling.
    Absent selection columns raise; masked/unknown selection values fail.
    Positive parallax enables Earth displacement and optional radial motion;
    otherwise use tangent motion only. No aberration or orbital model.
    """
    if release not in _ZERO_FLAGS:
        raise ValueError('release must be dr3 or dr4')
    if not isinstance(epoch, Time) or not epoch.isscalar or epoch.mask:
        raise ValueError('epoch must be an unmasked scalar Time')
    if not all(isinstance(x, (bool, np.bool_)) for x in (clean, parallax)):
        raise ValueError('clean and parallax must be boolean')
    with iers.conf.set_temp('auto_download', False):
        start = epoch.tcb
        year = float(start.jyear)
    if not np.isfinite(year):
        raise ValueError('invalid exposure epoch')
    required = {'source_id', 'ra', 'dec', 'ref_epoch', 'pmra', 'pmdec'}
    if max_ruwe is not None:
        if isinstance(max_ruwe, bool) or not isinstance(max_ruwe, Real):
            raise ValueError('max_ruwe must be numeric')
        max_ruwe = float(max_ruwe)
        if not np.isfinite(max_ruwe) or max_ruwe <= 0:
            raise ValueError('max_ruwe must be finite and positive')
        required.add('ruwe')
    if clean:
        required.update(_ZERO_FLAGS[release])
        if release == 'dr4':
            required.add('astrometry_origin')
    missing = required.difference(table.colnames)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    if {'RA', 'DEC'} & set(table.colnames):
        raise ValueError('Unexpected output coordinates; use raw Gaia columns')

    ids, masked = _values(table, 'source_id')
    if ids.dtype.kind not in 'iu':
        raise ValueError('source_id must be integer, never float')
    keep = np.ones(len(table), dtype=bool)
    rejected = {}

    def require(reason, valid):
        rejected[reason] = int(np.count_nonzero(keep & ~valid))
        keep[:] &= valid

    require('invalid_id', ~masked & (ids > 0))
    unique, counts = np.unique(ids[keep], return_counts=True)
    require('duplicate_id', ~np.isin(ids, unique[counts > 1]))
    ra = _values(table, 'ra', u.deg)
    dec = _values(table, 'dec', u.deg)
    ref = _values(table, 'ref_epoch', u.yr)
    east = _values(table, 'pmra', u.mas / u.yr)
    north = _values(table, 'pmdec', u.mas / u.yr)
    require('invalid_position', (ra >= 0) & (ra < 360) & (abs(dec) <= 90))
    require('invalid_ref_epoch', np.isfinite(ref))
    require('missing_pm', np.isfinite(east) & np.isfinite(north))
    if max_ruwe is not None:
        ruwe = _values(table, 'ruwe', u.one)
        require('ruwe', (ruwe > 0) & (ruwe <= max_ruwe))
    if clean:
        for name in _ZERO_FLAGS[release]:
            require(name, _clear(table, name))
        if release == 'dr4':
            origin, unknown = _values(table, 'astrometry_origin')
            require('astrometry_origin', ~unknown & (origin.astype(str) == 'all_source_astrometry'))

    out = Table(table[keep], copy=True)
    out.remove_columns(['ra', 'dec'])
    dt = year - ref[keep]
    # Adapt stcal.tweakreg._s3_catalog's tangent basis. Work in units of
    # initial distance, so no inversion of noisy or missing parallaxes.
    sky = UnitSphericalRepresentation(ra[keep] * u.deg, dec[keep] * u.deg)
    basis = sky.unit_vectors()
    direction = sky.to_cartesian().xyz.value
    velocity = basis['lon'].xyz.value * east[keep] + basis['lat'].xyz.value * north[keep]
    xyz = direction + velocity * (dt * u.mas.to(u.rad))
    use = np.zeros(len(out), dtype=bool)
    rv_used = np.zeros_like(use)
    if parallax and 'parallax' in out.colnames:
        plx = _values(out, 'parallax', u.mas)
        use = np.isfinite(plx) & (plx > 0)
        if use.any():
            earth = get_body_barycentric('earth', start, ephemeris='builtin').xyz.to_value(u.au)
            xyz[:, use] -= earth[:, None] * (plx[use] * u.mas.to(u.rad))
            if 'radial_velocity' in out.colnames:
                rv = _values(out, 'radial_velocity', u.km / u.s)
                rv_used = use & np.isfinite(rv)
                travel = rv[rv_used] * (u.km / u.s).to(u.au / u.yr) * dt[rv_used]
                xyz[:, rv_used] += direction[:, rv_used] * travel * plx[rv_used] * u.mas.to(u.rad)
    if not np.isfinite(xyz).all() or np.any(np.all(xyz == 0, axis=0)):
        raise ValueError('Invalid propagated direction')
    result = UnitSphericalRepresentation.from_cartesian(CartesianRepresentation(xyz))
    out['RA'] = result.lon.to_value(u.deg) % 360
    out['DEC'] = result.lat.to_value(u.deg)
    stats = dict(release=release, epoch_jyear_tcb=year, n_input=len(table), n_output=len(out),
                 rejected=rejected, clean=bool(clean), max_ruwe=max_ruwe,
                 zero_flags=list(_ZERO_FLAGS[release]) if clean else [],
                 required_origin='all_source_astrometry' if clean and release == 'dr4' else None,
                 parallax=bool(parallax), n_parallax=int(use.sum()), n_pm_only=int((~use).sum()),
                 n_radial_velocity=int(rv_used.sum()),
                 observer='Earth barycenter position (builtin; not Roman)' if use.any() else 'SSB')
    return out, stats
