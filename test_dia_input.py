"""Offline synthetic DIA input checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from dia_input import read_frame


class FrameTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'image.fits'
        w = WCS(naxis=2)
        w.wcs.ctype = ['DEC--TAN', 'RA---TAN']
        w.wcs.crval = [-15., 75.]
        w.wcs.crpix = [4., 3.]
        w.wcs.cdelt = [0.0001, -0.0001]
        primary = fits.PrimaryHDU()
        primary.header.update(FILTER='F158', BUNIT='MJy/sr', TIMESYS='TAI')
        primary.header['MJD-OBS'] = 60000.
        self.a = np.ones((5, 7))
        self.hd = fits.HDUList([primary, fits.ImageHDU(-self.a, w.to_header(), name='SCI'),
                                fits.ImageHDU(self.a.copy(), name='ERR')])

    def read(self):
        self.hd.writeto(self.path, overwrite=True)
        return read_frame(self.path)

    def check_wcs(self, w, expected):
        np.testing.assert_allclose(w.pixel_to_world_values(3., 2.), expected, atol=1e-8, rtol=0)
        xy = np.array([[1., 3.], [2., 1.]])
        np.testing.assert_allclose(w.world_to_pixel_values(*w.pixel_to_world_values(*xy)),
                                   xy, atol=1e-4, rtol=0)

    def test_fits(self):
        for i, name in enumerate(('DQ', 'DQ2', 'MASK', 'WEIGHT', 'NEXP', 'COVERAGE')):
            plane = np.zeros_like(self.a, dtype=np.uint32)
            if i < 3:
                plane[0, i] = 2**31
            else:
                plane[:] = 1
                plane[0, i] = 0
            self.hd.append(fits.ImageHDU(plane, name=name))
        self.hd['SCI'].data[1, 0] = np.inf
        self.hd['ERR'].data[1, 1:4] = [0, -1, np.nan]
        data, err, w, band, unit, mjd = self.read()
        self.path.unlink()
        self.check_wcs(w, (75., -15.))
        self.assertEqual((band, unit), ('F158', 'MJy/sr'))
        self.assertAlmostEqual(mjd, 60000. - 37/86400, places=9)
        expected = -self.a
        expected[0, :6] = expected[1, :4] = np.nan
        np.testing.assert_equal(data, expected)
        np.testing.assert_equal(err, -expected)

    def test_primary(self):
        h = self.hd[0].header.copy()
        del h['MJD-OBS'], h['TIMESYS']
        h['DATE-OBS'] = '2023-02-25T00:00:00'
        h.update(WCS(self.hd['SCI'].header).to_header())
        self.hd = fits.HDUList([fits.PrimaryHDU(self.a.astype(int), h), self.hd['ERR']])
        data, err, w, _, _, mjd = self.read()
        self.assertEqual(mjd, 60000.)
        self.assertEqual(data.dtype.kind + err.dtype.kind, 'ff')
        self.check_wcs(w, (75., -15.))

    def test_reject_metadata(self):
        for key, value in [('BUNIT', ''), ('BUNIT', 'bogus'), ('FILTER', ''),
                           ('TIMESYS', 'LOCAL'), ('MJD-OBS', 'NaN'), ('MJD-OBS', None)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                if value is None:
                    del self.hd[0].header[key]
                else:
                    self.hd[0].header[key] = value
                try:
                    self.read()
                finally:
                    self.hd[0].header.update(BUNIT='MJy/sr', FILTER='F158', TIMESYS='UTC')
                    self.hd[0].header['MJD-OBS'] = 60000.

    def test_reject_planes(self):
        self.hd['ERR'].header['BUNIT'] = 'Jy/sr'
        with self.assertRaisesRegex(ValueError, 'unit mismatch'):
            self.read()
        del self.hd['ERR'].header['BUNIT']
        self.hd.append(fits.ImageHDU(self.a.T, name='DQ2'))
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            self.read()
        del self.hd['DQ2']
        del self.hd['ERR']
        with self.assertRaisesRegex(ValueError, 'ERR'):
            self.read()

    def test_no_sky(self):
        self.hd['SCI'] = fits.ImageHDU(self.a, name='SCI')
        with self.assertRaisesRegex(ValueError, 'celestial'):
            self.read()

    def test_roman(self):
        from roman_datamodels.datamodels import ImageModel

        path = self.path.with_name('synthetic_cal.asdf')
        with ImageModel.create_fake_data(shape=(16, 16)) as m:
            m.meta.instrument.optical_element = 'F158'
            m.meta.exposure.type = 'WFI_IMAGE'
            m.meta.exposure.start_time = Time(60000., format='mjd', scale='utc')
            steps = ('assign_wcs dark dark_decay dq_init flat_field flux linearity '
                     'outlier_detection photom source_catalog ramp_fit refpix '
                     'saturation skymatch tweakreg wfi18_transient')
            m.meta.cal_step = dict.fromkeys(steps.split(), 'INCOMPLETE')
            m.meta.cal_step.assign_wcs = 'COMPLETE'
            m.data[:] = -2
            m.err[:] = 1
            m.dq[:] = m.dq2[:] = 0
            m.dq[0, 0] = 1
            m.dq2[0, 1] = 2
            m.err[0, 2] = 0
            expected = m.meta.wcs(3., 2.)
            m.save(path)
        data, err, w, band, unit, mjd = read_frame(path)
        path.unlink()
        self.assertEqual((band, unit, mjd), ('F158', 'DN/s', 60000.))
        self.check_wcs(w, expected)
        valid = np.ones((16, 16))
        valid[0, :3] = np.nan
        np.testing.assert_equal(data, -2 * valid)
        np.testing.assert_equal(err, valid)


if __name__ == '__main__':
    unittest.main()
