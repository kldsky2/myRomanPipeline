"""Offline CLI regressions using small engineering fixtures only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parent


class ScienceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import asdf
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = root = Path(cls.temp.name)
        y, x = np.mgrid[-6:7, -6:7]
        k = np.exp(-.5*(x*x+y*y))
        k /= k.sum()
        np.save(root/'k.npy', k)
        d = np.random.default_rng(21).normal(10., 1., (101, 101))
        d[19:32, 19:32] += 800*k
        q = np.zeros(d.shape, np.uint32)
        q[75, 25] = 2
        np.savez(root/'im.npz', data=d, err=np.ones_like(d), dq=q, jy_per_unit=1.e-8)
        (root/'xy.csv').write_text('id,x,y\nstar,25,25\nblank,75,75\nbad,25,75\nedge,1,1\n')
        cube = np.arange(27, dtype=np.uint16).reshape(3, 3, 3)
        dq = np.zeros(cube.shape, np.uint8)
        dq[1:, 1, 1] = 6
        np.savez(root/'r.npz', data=cube, resultantdq=dq)
        np.savez(root/'sat.npz', data=np.full((3, 3), 20))
        np.savez(root/'ref.npz', data=cube[0], dq=q[:3, :3])
        tree = {'roman': {'meta': {'ref_file': {'crds': {'context': 'roman_0001.pmap'}, 'gain': 'crds://test.asdf'}}}}
        asdf.AsdfFile(tree).write_to(root/'audit.asdf')

    def run_cli(self, name, *args, fail=False):
        cmd = [sys.executable, '-B', str(SRC/f'roman_{name}.py'), *args]
        proc = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=90,
                              env=dict(os.environ, MPLCONFIGDIR=str(self.root/'mpl'), XDG_CACHE_HOME=str(self.root/'cache')))
        self.assertEqual(proc.returncode == 0, not fail, proc.stderr)
        return proc.stderr if fail else proc.stdout

    def output(self, name, out, *args):
        self.run_cli(name, *args, '--out', out)
        return json.loads((self.root/out).read_text())

    def test_help(self):
        for name in ('detector', 'forced', 'psf', 'inject'):
            self.assertIn('usage:', self.run_cli(name, '--help'))

    def test_detector(self):
        r = self.output('detector', 'r.json', 'ramp', 'r.npz', '--pixel', '1', '1', '--threshold', '20')['ramp']
        self.assertEqual(r['first_saturation'], {'resultantdq': 1, 'threshold': 2})
        rr = self.output('detector', 'sat.json', 'ramp', 'r.npz', '--pixel', '1', '1', '--sat-ref', 'sat.npz')
        self.assertEqual(rr['ramp']['first_saturation'], r['first_saturation'])
        self.assertEqual(r['planes'][2]['dq']['resultantdq']['bit_counts'], {'2': 1, '4': 1})
        self.assertEqual(self.output('detector', 'ref.json', 'reference', 'ref.npz')['arrays']['data']['mean'], 4.)
        self.assertTrue(self.output('detector', 'audit.json', 'audit', 'audit.asdf', '--fixture', '--context', 'roman_0002.pmap')['audit']['mismatch'])
        self.assertIn('pmap missing', self.run_cli('detector', 'calibrate', 'audit.asdf', '--cache', '.', '--context', 'roman_0001.pmap', '--out', 'cal', fail=True))

    @unittest.skipUnless(__import__('importlib.util',fromlist=['find_spec']).find_spec('roman_datamodels'),'optional roman_datamodels')
    def test_datamodels(self):
        from roman_datamodels.datamodels import ScienceRawModel, ImageModel
        raw = ScienceRawModel.create_fake_data(shape=(3, 10, 10))
        raw.save(str(self.root/'raw.asdf'))
        r = self.output('detector', 'raw.json', 'ramp', 'raw.asdf', '--fixture')
        self.assertEqual(r['ramp']['shape'], [3, 10, 10])
        self.assertEqual(r['ramp']['saturation_sources'], [])
        im = ImageModel.create_fake_data(shape=(51, 51))
        im.meta.product_type = 'L2'
        im.meta['cal_step'] = dict.fromkeys(('dq_init', 'saturation', 'linearity', 'dark', 'ramp_fit', 'flat_field'), 'COMPLETE')
        im.meta.cal_step['photom'] = 'COMPLETE'
        for key in 'assign_wcs dark_decay flux outlier_detection source_catalog refpix skymatch tweakreg wfi18_transient'.split():
            im.meta.cal_step[key] = 'INCOMPLETE'
        im.meta.photometry.pixel_area = 2.e-13
        im.meta.photometry.conversion_megajanskys = 2.
        im.data[:] = 0
        im.err[:] = 1
        im.dq[:] = 0
        im.dq2[:] = 0
        im.save(str(self.root/'image.asdf'))
        result = self.output('forced', 'im.json', 'image.asdf', 'xy.csv', '--fixture', '--ee', '1')
        self.assertTrue(result['fixture'])
        self.assertAlmostEqual(result['jy_per_unit'], 4.e-7, places=12)
        self.assertEqual(result['rows'][0]['aperture']['jy'], 0.)

    def test_forced(self):
        import math
        rows = self.output('forced', 'f.json', 'im.npz', 'xy.csv', '--psf', 'k.npy', '--ee', '.9', '--psf-ee', '1', '--limits')['rows']
        self.assertEqual([r['status'] for r in rows], ['OK', 'OK', 'MASK', 'EDGE'])
        m = rows[0]['psf']
        self.assertAlmostEqual(m['flux'], 800., delta=16.)
        self.assertAlmostEqual(m['ab_err'], 2.5/math.log(10)/m['snr'])
        self.assertAlmostEqual(rows[0]['aperture']['total']*.9, rows[0]['aperture']['flux'])
        self.assertIn('upper_jy', rows[1]['psf'])
        self.assertNotIn('upper_jy', m)
        self.assertNotIn('ab', self.output('forced', 'noee.json', 'im.npz', 'xy.csv')['rows'][0]['aperture'])
        self.assertIn('EE must', self.run_cli('forced', 'im.npz', 'xy.csv', '--ee', '0', '--out', 'bad.json', fail=True))

    def test_psf_point_and_grid(self):
        # Reach the data check without loading optics or downloading files.
        args = ('generate', '--data', '.', '--filter', 'F158', '--detector', 'WFI01', '--out', 'point')
        for coords, expected in [
                (('--point', '2044', '2044'), 'version.txt'),
                (('--grid', '3'), 'version.txt'),
                (('--grid', '0'), 'Grid side'),
                (('--point', '4088', '1'), 'Field outside'),
                (('--point', '1', '2', '--grid', '2'), 'not allowed')]:
            with self.subTest(coords=coords):
                self.assertIn(expected, self.run_cli('psf', *args, *coords, fail=True))
        self.assertFalse((self.root/'point').exists())

    def test_psf(self):
        r = self.output('psf', 'psf.json', 'refs', 'im.npz', 'xy.csv', '--psf', 'k.npy')
        self.assertEqual(r['references'], ['star'])
        self.assertEqual(r['residual_trends']['phase_x'][0]['n'], 1)
        auto = self.output('psf', 'auto.json', 'refs', 'im.npz', '-', '--psf', 'k.npy')
        self.assertTrue(any(s['reference'] and abs(s['x']-25)<.5 for s in auto['rows']))
        self.assertIn('version.txt', self.run_cli('psf', 'generate', '--grid', '2', '--data', '.', '--filter', 'F158', '--detector', 'WFI01', '--out', 'grid', fail=True))

    def test_inject(self):
        r = self.output('inject', 'inj.json', 'im.npz', 'xy.csv', '--psf', 'k.npy', '--flux', '0.01', '500','--dao-fwhm','2.35')
        self.assertEqual(r['dao_trials'][1]['hits'],1)
        self.assertEqual((r['valid_controls'], r['controls_above']), (2, 1))
        self.assertEqual([s['recovered'] for s in r['summary']], [0, 1])
        self.assertAlmostEqual(r['summary'][1]['median_delta_over_input'], 1., places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
