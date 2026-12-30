"""Small engineering fixtures only; no science fit or reference PSF simulation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy import sparse
from scipy.sparse.linalg import cg
import phot_crowd as crowd
import phot_qa as qa


class TestSparseNormal(unittest.TestCase):
    def test_restart_real_cg(self):
        # SPD Gram chain of overlapping pairs, not an exposure or PSF fit.
        C = sparse.diags([.5, 1.0000001, .5], [-1, 0, 1], shape=(400, 400), format='csr')
        b = np.zeros(400)
        b[0] = 1.
        first, status = cg(C, b, rtol=1e-7, maxiter=150)
        self.assertEqual(status, 150)
        self.assertGreater(np.linalg.norm(b - C @ first), 1e-7)
        with patch('builtins.print') as log:
            x = crowd._solve_normal(C, b, 'chain')
        rel = np.linalg.norm(b - C @ x) / np.linalg.norm(b)
        self.assertLessEqual(rel, 1e-7)
        log.assert_called_once()
        self.assertIn('chain:', log.call_args.args[0])
        self.assertIn(f'relres={rel:.6e}', log.call_args.args[0])

    def test_first_pass_unchanged(self):
        C = sparse.eye(3, format='csr')
        for b in (np.arange(3.), np.zeros(3)):
            with patch.object(crowd, 'cg', wraps=cg) as solve, patch('builtins.print') as log:
                np.testing.assert_array_equal(crowd._solve_normal(C, b, 'easy'), b)
            solve.assert_called_once_with(C, b, rtol=1e-7, maxiter=150)
            log.assert_not_called()

    def test_reject_bad_restart(self):
        C = sparse.eye(2, format='csr')
        b = np.full(2, 1e-10)
        first = np.zeros(2)
        # Even a tiny absolute residual can be too large relative to b.
        for result in ((b, 1500), (b, -1), (b * 1.000001, 0), (b * np.nan, 0)):
            with patch.object(crowd, 'cg', side_effect=[(first, 150), result]) as solve, \
                    patch('builtins.print') as log:
                with self.assertRaisesRegex(ValueError, 'bad: sparse fit failed .*relres='):
                    crowd._solve_normal(C, b, 'bad')
            self.assertEqual(solve.call_count, 2)
            solve.assert_called_with(C, b, x0=first, rtol=1e-7, maxiter=1500)
            log.assert_not_called()

    def test_no_retry_on_breakdown(self):
        b = np.ones(2)
        for result in ((b, -1), (b * np.nan, 0), (b * np.inf, 150)):
            with patch.object(crowd, 'cg', return_value=result) as solve:
                with self.assertRaisesRegex(ValueError, 'broken: sparse fit failed'):
                    crowd._solve_normal(sparse.eye(2), b, 'broken')
            solve.assert_called_once()


class TestDQPolicy(unittest.TestCase):
    @unittest.skipUnless(os.getenv('ROMAN_LEGACY_NPZ'), 'optional local legacy archive')
    def test_local_legacy_render(self):
        from phot_figures import _cached_diagnostic
        path = Path(os.environ['ROMAN_LEGACY_NPZ'])
        with np.load(path, allow_pickle=False) as z, tempfile.TemporaryDirectory() as tmp:
            fig = _cached_diagnostic(z, path.name)
            self.assertIn('Legacy', fig.axes[0].get_title())
            self.assertEqual(len(fig.axes), 5)
            dest = Path(tmp)/'legacy.png'
            fig.savefig(dest, dpi=90)
            self.assertTrue(dest.read_bytes().startswith(b'\x89PNG'))

    def test_precision_vetoes(self):
        dq = np.array([0, 4096, 1, 2, 4097, 4098, 4, 2**14, 2**31, 4096, 0, 0, 0], dtype=np.uint32)
        dq2 = np.zeros_like(dq)
        dq2[9] = 1
        sci = np.ones(dq.shape)
        sci[-1] = np.nan
        err = np.full_like(sci, 2.)
        err[-3:-1] = [0., np.inf]
        for policy in ('strict', 'official', 'adaptive'):
            valid, weight, counts = crowd._pixels(sci, err, dq, dq2, policy)
            extra = int(policy == 'adaptive')
            np.testing.assert_array_equal(np.flatnonzero(valid), np.arange(1+extra))
            np.testing.assert_array_equal(weight[:2], [.25, .0625*extra])
            self.assertFalse(weight[2:].any())
            self.assertEqual(counts['downweighted'], extra)
            self.assertEqual(counts['fit_pixels'], 1+extra)
            self.assertEqual(counts['dnu_clear_numeric'], 8)
            self.assertEqual(counts['safety_vetoes'], 7 if policy == 'official' else 0)
            self.assertEqual(counts['dq_policy'], policy)

    def test_soft_weight_does_not_suppress_noise_gate(self):
        f = SimpleNamespace(data=np.array([-8., 0., 8.]), bg=0., model=0., core=np.ones(3, bool),
                            e=np.ones(3), w=np.full(3, .25), dq_counts={'downweighted': 3})
        self.assertAlmostEqual(crowd._noise(f), 8*1.4826)

    def test_cli_without_training(self):
        import roman_phot
        for args, expected in (([], 'strict'), (['--dq-policy', 'adaptive'], 'adaptive')):
            with patch.object(sys, 'argv', ['phot', '1', '2', '--no-figures', '--method', 'crowdscope', *args]):
                o = roman_phot.arguments()
            self.assertIsNone(o.training)
            with tempfile.TemporaryDirectory() as tmp, patch.object(crowd, 'run', side_effect=ValueError('stop')) as run:
                with self.assertRaisesRegex(ValueError, 'stop'):
                    roman_phot.execute(o, Path(tmp), ['/fixture_wfi16_f158_cal.asdf'], None, {})
                self.assertTrue(run.call_args.kwargs['tables_only'])
                self.assertEqual(run.call_args.kwargs['dq_policy'], expected)

    def test_cached_panels(self):
        from phot_figures import _cached_diagnostic
        sci = np.array([[12., 50., 14.], [15., np.nan, 17.]])
        dq = np.array([[0, 2, 4096], [1, 0, 0]], dtype=np.uint32)
        dq2 = np.zeros_like(dq)
        dq2[1, 2] = 1
        err = np.full_like(sci, 2.)
        valid, _, counts = crowd._pixels(sci, err, dq, dq2, 'adaptive')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fixture.npz'
            np.savez(path, sci=sci, obs=np.where(valid, sci-9, np.nan), background=9.,
                     model=np.ones_like(sci), err=err, dq=dq, dq2=dq2, valid=valid, sigma=2., **counts)
            with np.load(path, allow_pickle=False) as z:
                fig = _cached_diagnostic(z, 'fixture')
            fig.savefig(Path(tmp)/'fixture.pdf')
        original, flags, model, resid, norm = [ax.images[0].get_array() for ax in fig.axes]
        np.testing.assert_array_equal(original.filled(np.nan), sci)
        np.testing.assert_array_equal(flags, [[0, 6, 1], [5, 4, 3]])
        np.testing.assert_array_equal(model, np.full_like(sci, 10.))
        for plane in (resid, norm):
            np.testing.assert_array_equal(plane.mask, ~valid)
        np.testing.assert_array_equal(resid.compressed(), [2., 4.])
        np.testing.assert_array_equal(norm.compressed(), [1., 2.])


class TestResidualGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.frames = [SimpleNamespace(name=f'f{i}.asdf', sigma=s, data=np.arange(9.).reshape(3, 3),
                                       bg=1., model=np.ones((3, 3)), valid=np.eye(3, dtype=bool))
                       for i, s in enumerate([5., 5.067203099966718, 4.])]

    def test_strict_boundary_and_no_figures(self):
        with patch.object(crowd, '_diagnostic_figure') as draw:
            crowd._check_residuals(self.frames[:1], self.out, None)
            for s in (np.nextafter(5., np.inf), np.nan, np.inf):
                self.frames[1].sigma = s
                with self.assertRaisesRegex(ValueError, 'f1.asdf: unacceptable residual noise scale'):
                    crowd._check_residuals(self.frames, self.out, {'tables_only': True})
            draw.assert_not_called()
        self.assertFalse(list(self.out.iterdir()))

    def test_mask_residual_and_rejection(self):
        with self.assertRaisesRegex(ValueError, '5.067203099966718'):
            crowd._check_residuals(self.frames, self.out, None)
        folder = self.out/'rejected_diagnostics'
        self.assertEqual({p.stem for p in folder.glob('*.pdf')}, {'f0', 'f1', 'f2'})
        self.assertTrue((folder/'f1_failed_residual.png').read_bytes().startswith(b'\x89PNG'))
        self.assertIn('limit 5', (folder/'FAILED.txt').read_text())
        f = self.frames[1]
        fig = crowd._diagnostic_figure(f.name, f.data-f.bg, f.model, f.valid, f.sigma, 'FAILED FRAME')
        obs, _, model, residual, norm = [ax.images[0] for ax in fig.axes]
        self.assertIn('Legacy', fig.axes[0].get_title())
        self.assertTrue(norm.get_array().mask.all())
        self.assertEqual(obs.get_clim(), model.get_clim())
        np.testing.assert_array_equal(residual.get_array().mask, ~f.valid)
        np.testing.assert_array_equal(residual.get_array().compressed(), [-2., 2., 6.])

    def test_multiple_errors_keep_original_reason(self):
        self.frames[0].model[0, 0] = np.nan
        with patch.object(crowd, '_diagnostic_figure', side_effect=OSError('disk full')) as draw:
            with self.assertRaisesRegex(ValueError, 'non-finite model.*5.067203.*disk full'):
                crowd._check_residuals(self.frames, self.out, {})
            self.assertEqual(draw.call_count, 5)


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
