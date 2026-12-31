"""Offline synthetic Roman WFI regression and reusable target fixture generator."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def synthetic(root):
    from astropy.coordinates import ICRS
    from astropy.modeling import models as M
    from astropy.time import Time
    from gwcs import WCS, coordinate_frames as cf
    from roman_datamodels.datamodels import ImageModel
    from roman_datamodels.dqflags import pixel
    root.mkdir(parents=True)
    (root/'difference').mkdir()
    data = root/'L2'
    data.mkdir()
    y, x = np.indices((101, 101))
    scale = .11/3600
    psf = np.exp(-.5*((x-50)**2+(y-50)**2))
    np.save(root/'kernel.npy', psf[43:58, 43:58])
    for i, case in enumerate(('positive', 'negative', 'sat', 'dq2', 'quality', 'baderr')):
        band = 'F062' if i == 1 else 'F158'
        folder = data/band
        folder.mkdir(exist_ok=True)
        with ImageModel.create_fake_data(shape=x.shape) as im:
            m = im.meta
            m.product_type = 'L2'
            m.instrument.optical_element = band
            m.instrument.detector = 'WFI01'
            e = m.exposure
            e.type = 'WFI_IMAGE'
            e.start_time = Time(60000.+i, format='mjd', scale='utc')
            e.effective_exposure_time = 50.
            e.engineering_quality = 'OK'
            e.data_problem = None
            e.truncated = case == 'quality'
            steps = ('assign_wcs dark dark_decay dq_init flat_field flux linearity '
                     'outlier_detection photom source_catalog ramp_fit refpix '
                     'saturation skymatch tweakreg wfi18_transient')
            m.cal_step = dict.fromkeys(steps.split(), 'COMPLETE')
            if i == 1:
                m.cal_step.flux = 'INCOMPLETE'
            m.photometry.pixel_area = 2.e-13
            m.photometry.conversion_megajanskys = 2.
            cx, cy = 50+i, 50-i
            transform = ((M.Shift(-cx) & M.Shift(-cy)) | (M.Scale(scale) & M.Scale(-scale)) |
                         M.Pix2Sky_TAN() | M.RotateNative2Celestial(359.9999, 20, 180))
            m.wcs = WCS(transform, input_frame=cf.Frame2D(name='detector'),
                        output_frame=cf.CelestialFrame(reference_frame=ICRS(), name='sky'))
            if not i:
                with (root/'difference/Rank.csv').open('w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['id', 'ra', 'dec', 'match', 'ab_score'])
                    for key, offset in [('D00002', 0), ('D01', -22), ('D03', 48), ('D04', 500)]:
                        w.writerow([key, *m.wcs(cx+offset, cy, with_bounding_box=False), 'AB only', 9])
            im.data[:] = 10.
            im.data[cy, cx] += -10 if i == 1 else 20
            im.data[cy-5, cx+6] += 50
            im.err[:] = 1.
            im.dq[:] = im.dq2[:] = 0
            if case == 'sat': im.dq[cy, cx] = int(pixel.SATURATED.value)
            if case == 'dq2': im.dq2[cy, cx] = 1
            if case == 'baderr': im.err[cy, cx] = 0
            im.save(folder/f'{case}_cal.asdf')


if __name__ == '__main__' and '--fixture' in sys.argv:
    import argparse
    from roman_detector import offline
    offline()
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', type=Path, required=True)
    synthetic(parser.parse_args().fixture)
    sys.exit(0)


def table(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


class TargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)/'synthetic'
        synthetic(cls.root)
        cls.rank = cls.root/'difference/Rank.csv'

    def setUp(self):
        self.out = self.root/self._testMethodName

    def process(self, *args, local=None):
        import roman_target
        from types import SimpleNamespace
        from unittest.mock import Mock
        render = Mock()
        with patch.dict(sys.modules, target_report=SimpleNamespace(render=render)):
            roman_target.main([*map(str, args), '--local', str(local or self.root/'L2'), '--out', str(self.out)])
        render.assert_called_once_with(self.out)
        return table(self.out/'Photometry.csv')

    def test_rank_and_measurements(self):
        import roman_datamodels as rdm
        with patch.object(rdm, 'open', wraps=rdm.open) as opened:
            rows = self.process('--difference', self.rank.parent, '--top', 4, '--psf', self.root/'kernel.npy')
        self.assertEqual(opened.call_count, 6)
        self.assertEqual(table(self.out/'Candidates.csv'), table(self.rank))
        self.assertEqual(len(rows), 24)
        run = json.loads((self.out/'run.json').read_text())
        self.assertEqual(run['origin']['rank_rows'], [1, 2, 3, 4])
        self.assertEqual(run['counts']['PASS'], 7)
        subset = {Path(r['file']).name.split('_')[0]:r for r in rows if r['id'] == 'D00002'}
        self.assertEqual({k:r['status'] for k,r in subset.items()},
                         dict(positive='PASS', negative='PASS', sat='SATURATED', dq2='MASK', quality='HOLD', baderr='MASK'))
        self.assertEqual(subset['dq2']['dq2_or'], '1')
        self.assertEqual(subset['quality']['truncated'], 'True')
        self.assertEqual(float(subset['negative']['mjd']), 60001.)
        scale = 1.e15*np.deg2rad(.11/3600)**2
        for key, sign in [('positive', 1), ('negative', -1)]:
            r = subset[key]
            self.assertAlmostEqual(float(r['flux_njy']), sign*20*scale, delta=.001)
            self.assertGreater(float(r['err_njy']), 0)
            self.assertEqual(r['psf_status'], 'OK')
            self.assertGreater(sign*float(r['psf_njy']), 0)
            self.assertFalse(Path(r['stamp']).is_absolute())
            image = np.load(self.out/r['stamp'], allow_pickle=False)
            self.assertEqual(image.shape, (41,41))
            self.assertAlmostEqual(image[20,20], sign*20*scale, delta=.01)
            self.assertEqual(np.unravel_index(np.nanargmax(image), image.shape), (25,14))
        self.assertTrue(np.isnan(np.load(self.out/subset['sat']['stamp'])[20,20]))
        self.assertTrue(any(r['status'] == 'EDGE' for r in rows))
        for r in rows:
            if r['status'] != 'PASS':
                self.assertFalse(r['flux_njy'] or r['err_njy'])
            if r['id'] == 'D04':
                self.assertEqual(r['status'], 'NO_COVERAGE')
                self.assertFalse(r['stamp'])

    def test_alias_and_filter(self):
        rows = self.process('--difference', self.rank.parent, '--sources', 'D00001', 'D2', '--filters', 'f062')
        self.assertEqual([r['id'] for r in rows], ['D01', 'D00002'])
        self.assertEqual([r['band'] for r in rows], ['F062']*2)
        self.assertEqual(float(rows[0]['flux_njy']), 0.)
        with self.assertRaises(FileExistsError):
            self.process(0, 0)

    def test_coordinates(self):
        rows = self.process(359.9999, 20, '--filters', 'F062')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['status'], 'PASS')
        self.assertAlmostEqual(float(rows[0]['x']), 51.)
        self.assertLess(float(rows[0]['flux_njy']), 0)

    def test_invalid(self):
        rank = ['--difference', self.rank.parent]
        for args in ([360, 20], [1], [0, 0, '--top', 1], rank, [*rank, '--top', 0],
                     [*rank, '--sources', 'D1', 'D01'], [*rank, '--sources', 'D99'],
                     [0, 0, *rank, '--top', 1]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.process(*args)
        self.assertFalse(self.out.exists())

    def test_failed_frame_and_units(self):
        import roman_datamodels as rdm
        local = self.root/'invalid'
        local.mkdir()
        (local/'broken_cal.asdf').write_bytes(b'corrupt')
        with rdm.open(str(self.root/'L2/F062/negative_cal.asdf')) as im:
            im.meta.photometry.conversion_megajanskys = -1.
            im.save(local/'units_cal.asdf')
        rows = self.process('--difference', self.rank.parent, '--top', 2, local=local)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r['status'] == 'FRAME_ERROR' and r['reason'] for r in rows))
        self.assertIn('Invalid photometric conversion', rows[-1]['reason'])


if __name__ == '__main__':
    unittest.main()
