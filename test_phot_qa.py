"""Small engineering fixtures only; no science fit or reference PSF simulation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
import phot_qa as qa


class TestQA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / 'run'
        self.out = self.base / 'out'
        (self.root / 'crowdscope').mkdir(parents=True)
        self.z = dict(obs=np.arange(25.).reshape(5, 5), model=np.ones((5, 5)),
                      err=np.full((5, 5), 2.), valid=np.ones((5, 5), bool),
                      core=np.ones((5, 5), bool), psf=np.ones((41, 41)))
        self.z['core'][0] = False
        self.z['valid'][1, 2] = False
        self.z['err'][1, 3] = 0
        self.cat = pd.DataFrame(dict(source_id=['C000001', 'C000002'], distance_arcsec=[2, 1],
                                     ra=[20., 20.001], dec=[10., 10.]))
        self.cat.to_csv(self.root / 'catalog.csv', index=False)
        self.t = pd.DataFrame([
            ['a.asdf', 'F106', 'C000001', 'archive', 1, 'mutual', True, 'A', 10, 1, 12, 1.2],
            ['b.asdf', 'F158', 'C000001', 'rerun', 2, 'mutual', True, 'B', 20, 2, 10, .5],
            ['a.asdf', 'F106', 'C000002', None, None, 'crowd_only', False, 'C', 0, 0, 1, None],
            ['a.asdf', 'F106', None, 'archive', 3, 'official_only', False, 'D', 1, 1, None, None],
            ['b.asdf', 'F158', 'C000002', 'rerun', 4, 'mutual', False, 'E', 1, 1, 1, None]],
            columns='file band source_id origin label status strict class_code psf_flux psf_flux_err flux_njy ratio'.split())
        self.t.to_csv(self.root / 'photometry.csv', index=False)
        self.t[['file', 'band']].drop_duplicates().to_csv(self.root / 'inputs.csv', index=False)
        for stem in 'ab':
            np.savez(self.root / 'crowdscope' / (stem + '.npz'), **self.z)
        self.digest = qa.fingerprint(self.root)
        (self.root / 'summary.json').write_text(json.dumps(dict(status='COMPLETE', method='dual', science_hash=self.digest)))

    def cli(self, *args):
        return subprocess.run([sys.executable, '-B', str(Path(__file__).parent.resolve()), 'qa',
                               '--run', str(self.root), '--out', str(self.out), *args],
                              text=True, capture_output=True)

    def test_cli(self):
        w = WCS(naxis=2)
        w.wcs.crpix = [2, 2]
        w.wcs.crval = [20., 10.]
        w.wcs.cdelt = [-.001, .001]
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        header = w.to_header()
        header['BUNIT'] = 'MJy/sr'
        path = self.base / 'edge.fits'
        fits.writeto(path, np.ones((7, 7)), header)
        # An array for FITS extension routing only; not a physical STPSF reference.
        plane = self.base / 'routing.fits'
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((9, 9)), name='DET_SAMP')]).writeto(plane)
        r = self.cli('--sources', 'S0002', '--mosaic', str(path), '--size', '9', '--stpsf', str(plane))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.digest, qa.fingerprint(self.root))
        meta = json.loads((self.out / 'qa.json').read_text())
        self.assertEqual(meta['mosaic']['unit'], 'MJy/sr')
        for name in ('S0002_sky', 'stpsf', 'frame001_native', 'frame002_psf', 'l4_ratios', 'rerun_ratios'):
            self.assertGreater((self.out / (name + '.png')).stat().st_size, 1000)
        s = pd.read_csv(self.out / 'strict.csv')
        self.assertEqual(s.source_id.tolist(), ['C000001'] * 2)
        self.assertEqual(set(s.branch), {'l4', 'rerun'})
        self.assertEqual(s.reference_sn.tolist(), [10., 10.])
        q = pd.read_csv(self.out / 'quality_full.csv')
        self.assertEqual(q.rows.sum(), len(self.t))
        self.assertEqual(q[q.status == 'crowd_only'].branch.item(), 'l4')
        p = pd.read_csv(self.out / 'frame001_psf.csv')
        np.testing.assert_allclose(p.finite_ee, (p.aperture_pix / 5)**2)
        np.testing.assert_allclose(p.mean_sample, 1.)
        self.assertIn('new output', self.cli().stderr)

    def test_native(self):
        fig, n = qa.native(self.z, 'fixture')
        self.assertEqual(n, 18)
        d, m, r, e = [ax.images[0] for ax in fig.axes[:4]]
        self.assertEqual(d.get_clim(), m.get_clim())
        for im in (r, e):
            a, b = im.get_clim()
            self.assertEqual(a, -b)
            self.assertEqual(im.get_array().mask.sum(), 7)
        self.assertEqual(e.get_array()[2, 0], 4.5)
        del self.z['err']
        with self.assertRaisesRegex(ValueError, 'no L2 fallback'):
            qa.native(self.z, 'legacy')

    def test_rejection(self):
        self.assertIn('Not in this catalog', self.cli('--sources', 'S0999').stderr)
        self.assertIn('local FITS', self.cli('--stpsf', 'https://invalid.test/missing').stderr)
        (self.root / 'inputs.csv').write_text('changed')
        self.assertIn('fingerprint changed', self.cli().stderr)
        self.assertFalse(self.out.exists())

    def test_partial(self):
        log = self.root / 'official'
        log.mkdir()
        (log / 'availability.csv').write_text('file,status\na.asdf,archive\nb.asdf,unavailable\n')
        t = self.t.iloc[[2, 4]].copy()
        t.loc[4, ['origin', 'status']] = [None, 'no_reference']
        qa.comparisons(self.root, self.base, t, self.cat)
        q = pd.read_csv(self.base / 'quality_full.csv')
        self.assertEqual(set(q.branch), {'l4', 'unavailable'})
        self.assertEqual(qa.comparisons(self.root, self.base, t.drop(columns='strict'), self.cat),
                         'No cached comparison')

    def test_missing_dependency(self):
        with patch.dict(sys.modules, {'photutils.profiles': None}):
            with self.assertRaisesRegex(ImportError, 'CurveOfGrowth'):
                qa.profile(self.z['psf'], 4, 'test', self.base, 'fixture')

    def test_all_and_empty(self):
        t = self.t.copy()
        t['reference'] = ['l4', 'official', 'l4', 'l4', 'official']
        result = qa.comparisons(self.root, self.base, t, self.cat.iloc[1:])
        self.assertEqual(result, {'selected_strict': 0, 'full_rows': 5})
        self.assertFalse(list(self.base.glob('*ratios.png')))
        t.loc[0, 'ratio'] = 7
        with self.assertRaisesRegex(ValueError, 'strict pairs'):
            qa.comparisons(self.root, self.base, t, self.cat)


if __name__ == '__main__':
    unittest.main()
