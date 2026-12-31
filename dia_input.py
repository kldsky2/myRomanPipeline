"""Local DIA inputs. No reprojection, unit conversion of pixels or calibration."""
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS


_FLAGS = {'DQ', 'DQ2', 'PIXELDQ', 'PIXELDQ2', 'MASK', 'BADMASK'}
_COVERAGE = {'WHT', 'WEIGHT', 'NEXP', 'COVERAGE'}


class _SkyWCS:
    """Use the native transform, including distortion and world axis ordering."""

    def __init__(self, native, shape):
        self.native = native
        if native is None or native.pixel_n_dim != 2 or native.world_n_dim != 2:
            raise ValueError('Expected a 2-D celestial WCS')
        xy = (np.array(shape[::-1]) - 1) / 2
        sky = self.pixel_to_world_values(*xy)
        if not np.allclose(self.world_to_pixel_values(*sky), xy, rtol=0, atol=0.01):
            raise ValueError('WCS center round trip failed')

    def pixel_to_world_values(self, x, y):
        sky = self.native.pixel_to_world(x, y)
        if not isinstance(sky, SkyCoord):
            raise ValueError('Expected a celestial WCS')
        icrs = sky.icrs
        return icrs.ra.deg, icrs.dec.deg

    def world_to_pixel_values(self, ra, dec):
        return self.native.world_to_pixel(SkyCoord(ra, dec, unit='deg', frame='icrs'))


def _unit(value):
    if value is None or not str(value).strip():
        raise ValueError('Missing science unit')
    unit = u.Unit(str(value).strip())
    if not unit.bases:
        raise ValueError('Expected a dimensional science unit')
    return unit


def _frame(science, error, masks, native, band, unit, err_unit, time):
    if not isinstance(band, str) or band.strip().upper() in ('', 'NONE', 'UNKNOWN', 'N/A'):
        raise ValueError('Missing filter')
    parsed = _unit(unit)
    if err_unit is not None and _unit(err_unit) != parsed:
        raise ValueError('ERR unit mismatch')
    if not time.isscalar or np.any(time.mask) or not np.isfinite(time.utc.mjd):
        raise ValueError('Invalid observation time')
    data = np.array(science, dtype=float, copy=True)
    err = np.array(error, dtype=float, copy=True)
    if data.ndim != 2 or not data.size or err.shape != data.shape:
        raise ValueError('Expected matching 2-D science and ERR images')
    bad = ~np.isfinite(data) | ~np.isfinite(err) | (err <= 0)
    for name, plane in masks:
        plane = np.asarray(plane)
        if plane.shape != data.shape:
            raise ValueError(f'{name} shape mismatch')
        bad |= ~np.isfinite(plane) | ((plane <= 0) if name in _COVERAGE else (plane != 0))
    data[bad] = err[bad] = np.nan
    return (data, err, _SkyWCS(native, data.shape), band.strip().upper(),
            str(unit).strip(), float(time.utc.mjd))


def _roman(path):
    from roman_datamodels import datamodels

    with datamodels.open(path, memmap=False) as model:
        if not isinstance(model, datamodels.ImageModel):
            raise ValueError('Expected a Roman L2 ImageModel')
        meta = model.meta
        band = meta.instrument.optical_element
        if meta.exposure.type != 'WFI_IMAGE' or not str(band).startswith('F'):
            raise ValueError('Expected a Roman WFI imaging exposure')
        # RAD allows either unit and does not require a BUNIT keyword.
        flux = meta.get('cal_step', {}).get('flux')
        inferred = {'COMPLETE': 'MJy/sr', 'INCOMPLETE': 'DN/s', 'SKIPPED': 'DN/s'}.get(flux)
        unit = meta.get('bunit_data', inferred)
        if _unit(unit) not in (u.DN/u.s, u.MJy/u.sr) or (inferred and _unit(unit) != _unit(inferred)):
            raise ValueError('Inconsistent Roman flux status and science unit')
        masks = [('DQ', model.dq)]
        if hasattr(model, 'dq2'):
            masks.append(('DQ2', model.dq2))
        return _frame(model.data, model.err, masks, meta.wcs, band, unit,
                      meta.get('bunit_err'), Time(meta.exposure.start_time))


def _fits_time(header):
    scale = str(header.get('TIMESYS', 'UTC')).strip().lower()
    if scale not in ('utc', 'tai', 'tt', 'tdb', 'tcg', 'tcb'):
        raise ValueError('Unsupported TIMESYS')
    for key in ('MJD-OBS', 'MJD-BEG', 'EXPSTART', 'DATE-OBS', 'MJD-AVG', 'MJD-MID'):
        if key in header:
            if key == 'DATE-OBS':
                date = header[key].strip()
                if len(date) == 10 and 'TIME-OBS' in header:
                    date += 'T' + header['TIME-OBS'].strip()
                return Time(date, scale=scale)
            # Absolute FITS MJD keywords are days, not relative TIMEUNIT offsets.
            return Time(float(header[key]), format='mjd', scale=scale)
    raise ValueError('Missing observation time')


def read_frame(path):
    """Return data, ERR, zero-based ICRS degree WCS, filter, unit and UTC MJD.

    Use exposure start, falling back to a reported mean/midpoint for FITS
    without start metadata. ERR inherits the science unit when unspecified.
    Both arrays are independent floats with the same invalid pixels set to NaN.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == '.asdf':
        return _roman(path)
    with fits.open(path, memmap=False) as hd:
        names = [h.name.upper() for h in hd]
        if names.count('SCI') > 1 or names.count('ERR') != 1:
            raise ValueError('Expected one science image and exactly one ERR extension')
        sci = hd['SCI'] if 'SCI' in hd else hd[0]
        header = hd[0].header.copy()
        header.update(sci.header)
        wcs_header = sci.header if 'CTYPE1' in sci.header else hd[0].header
        if 'CTYPE1' not in wcs_header or 'CTYPE2' not in wcs_header:
            raise ValueError('Missing celestial WCS')
        native = WCS(wcs_header, fobj=hd)
        masks = ((h.name.upper(), h.data) for h in hd if h.name.upper() in _FLAGS | _COVERAGE)
        return _frame(sci.data, hd['ERR'].data, masks, native, header.get('FILTER'),
                      header.get('BUNIT'), hd['ERR'].header.get('BUNIT'), _fits_time(header))
