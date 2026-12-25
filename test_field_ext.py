"""Offline synthetic engineering checks; never use observations or remote services."""
import csv
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.modeling.models import Sersic2D
from astropy.wcs import WCS
from PIL import Image
import roman_catalog as cat
import roman_difference as diff
import roman_shape as shape


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class Field(unittest.TestCase):
    def setUp(self):
        guard = patch.object(socket.socket, 'connect', side_effect=AssertionError('Offline only'))
        guard.start()
        self.addCleanup(guard.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = self.dir/'products'
        self.args = ['100', '-20', '--out', str(self.out)]
        w = WCS(naxis=2)
        w.wcs.crpix = [33, 33]
        w.wcs.cdelt = [-0.00003, 0.00003]
        w.wcs.crval = [100, -20]
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        self.h = w.to_header()
        self.h.update(FILTER='F158', BUNIT='MJy/sr')
        self.y, self.x = np.indices((65, 65))

    def image(self, name, data, **kw):
        h = self.h.copy()
        h.update(kw)
        path = self.dir/name
        dq = np.zeros(data.shape, 'i2')
        dq[12, 12] = 1
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, h, name='SCI'),
                      fits.ImageHDU(dq, name='DQ'), fits.ImageHDU(np.ones_like(data), name='ERR')]).writeto(path)
        return str(path)

    def test_cross(self):
        paths, psfs = [], []
        y, x = np.indices((9, 9))-4
        for i, (sigma, flux) in enumerate([(1., 100), (1.4, 130), (1.2, 80)]):
            k = np.exp(-(x*x+y*y)/(2*sigma**2))
            k /= k.sum()
            psfs.append(str(self.dir/f'k{i}.fits'))
            fits.writeto(psfs[-1], k)
            paths.append(self.image(f'e{i}.fits', 4+i+flux*np.pad(k, 28), **{'MJD-OBS': 60000.+i}))
        diff.main(self.args+['--reference', paths[0], '--epochs', *paths[1:], '--reference-psf', psfs[0],
                             '--epoch-psfs', *psfs[1:], '--animate', '--radius', '5'])
        series = rows(self.out/'series.csv')
        np.testing.assert_allclose([float(r['psf_sum']) for r in series], [30, -20], atol=1e-7)
        self.assertGreater(float(series[0]['aperture_sum']), 28)
        self.assertGreater(float(series[0]['psf_err']), 0)
        with Image.open(self.out/'series.gif') as gif:
            self.assertEqual(gif.n_frames, 2)
        with fits.open(self.out/series[0]['file']) as hd:
            self.assertTrue(np.isnan(hd[0].data[12, 13]))
            self.assertEqual(hd['MASK'].data[0, 0], 1)
            self.assertLess(np.nanmax(abs(hd['RESIDUAL'].data)), 1e-8)

    def test_direct(self):
        a = np.zeros_like(self.x, float)
        ref = self.image('a', a)
        a[32, 32] = -5
        epoch = self.image('b', a)
        args = self.args+['--reference', ref, '--epochs', epoch]
        diff.main(args)
        r = rows(self.out/'series.csv')[0]
        self.assertAlmostEqual(float(r['aperture_sum']), -5)
        self.assertEqual(r['psf_sum'], '')
        with self.assertRaises(FileExistsError):
            diff.main(args)

    def test_gaussian(self):
        from astropy.convolution import Gaussian2DKernel
        k = Gaussian2DKernel(1.).array
        a = np.pad(k, 28)
        ref = self.image('a', a)
        epoch = self.image('b', 4*a)
        diff.main(self.args+['--reference', ref, '--epochs', epoch, '--fwhm', '2.354820045'])
        r = rows(self.out/'series.csv')[0]
        self.assertAlmostEqual(float(r['psf_sum']), 3.)
        self.assertEqual(json.loads((self.out/'run.json').read_text())['time_axis'], 'index')
        self.assertIsNone(diff.uncertainty(a, (None, None), (k, k)))

    def test_reject(self):
        a = np.ones_like(self.x, float)
        ref = self.image('ref', a)
        for k, v in [('FILTER', 'F106'), ('BUNIT', 'adu'), ('CRPIX1', 34)]:
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                diff.main(self.args+['--reference', ref, '--epochs', self.image(k, a, **{k: v})])
        with self.assertRaises(ValueError):
            diff.measure(a, 0, 0, 3, None, (None, None), ())
        with self.assertRaises(ValueError):
            diff.kernel(self.image('bad', np.zeros_like(a)))
        self.assertFalse(self.out.exists())

    def test_catalog(self):
        targets = self.dir/'targets.csv'
        targets.write_text('ra,dec\n0,0\n0.0002,0\n10,10\n20,20\n')
        ext = self.dir/'ext.csv'
        ext.write_text('R,D\n359.9999,0\n0.0001,0\n20,20\n')
        cat.main(['--sources', str(targets), '--local', str(ext), '--cols', 'R', 'D', '--out', str(self.out)])
        pairs = rows(self.out/'matches.csv')
        self.assertEqual([r['status'] for r in pairs], ['AMBIGUOUS']*3+['UNMATCHED', 'UNIQUE'])
        self.assertAlmostEqual(float(pairs[0]['separation_arcsec']), 0.36)
        self.assertEqual(pairs[2]['targets_per_external'], '2')

    def test_empty_invalid(self):
        ext = self.dir/'ext.csv'
        ext.write_text('ra,dec\n')
        cat.main(self.args+['--local', str(ext)])
        self.assertEqual(rows(self.out/'matches.csv')[0]['status'], 'UNMATCHED')
        with self.assertRaises(ValueError):
            cat.main(['360', '0', '--online', 'tap', '--out', str(self.dir/'bad')])
        with self.assertRaises(ValueError):
            cat.query('astroquery', None, 1801)

    def test_shape(self):
        galaxy = Sersic2D(20., 4., 1., 31.7, 32.2, 0.35, 0.42)(self.x, self.y)
        shape.main(self.args+['--image', self.image('galaxy', galaxy+7)])
        info = json.loads((self.out/'shape.json').read_text())
        self.assertAlmostEqual(info['sersic']['r_eff'], 4, delta=0.1)
        self.assertAlmostEqual(info['sersic']['ellip'], 0.35, delta=0.01)
        self.assertAlmostEqual(info['moments']['x'], 24.7, delta=0.1)
        with fits.open(self.out/'shape.fits') as hd:
            np.testing.assert_allclose(hd[0].data-hd['MODEL'].data, hd['RESIDUAL'].data)
            self.assertEqual(hd['MASK'].data[5, 5], 1)
        with self.assertRaises(ValueError):
            shape.analyze(np.ones_like(galaxy), None, (32, 32))


if __name__ == '__main__':
    unittest.main()
