"""Synthetic offline checks. Optional explicit --sample PROJECT RUN BAND_DIR OUT."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import vet_native as vet


def scene():
    y, x = np.indices((161, 161))
    image = np.random.default_rng(42).normal(10, .2, x.shape)
    for i in range(20, 141, 20):
        for j in range(20, 141, 20):
            image += 100*np.exp(-((x-i)**2+(y-j)**2)/(2*.85**2))
    return [image, np.ones_like(image), np.zeros_like(x, 'u4'), np.zeros_like(x, 'u4')]


class NativeTest(unittest.TestCase):
    def test_fit(self):
        row = dict(reason='quality_unknown_or_bad')
        a = vet._measure(scene(), 80., 80., row)
        self.assertEqual(row['status'], 'HOLD')
        self.assertEqual(row['psf_flag'], 'FITTED')
        self.assertLess(row['offset_px'], .05)
        self.assertLess(row['residual_fraction'], .03)
        self.assertAlmostEqual(row['sky'], 10, delta=.1)
        self.assertGreater(row['diagnostic_snr'], 10)
        np.testing.assert_allclose(a['residual'], a['image']-a['model'])

    def test_mask_edge_sky(self):
        from roman_datamodels.dqflags import pixel
        planes = scene()
        planes[3][80, 80] = 1
        row = {}
        self.assertTrue(vet._measure(planes, 80., 80., row)['mask'][12, 12])
        self.assertEqual(row['status'], 'MASK')
        planes[2][80, 81] = int(pixel.SATURATED.value)
        vet._measure(planes, 80., 80., row)
        self.assertEqual(row['status'], 'SATURATED')
        self.assertNotIn('diagnostic_snr', row)
        vet._measure(planes, 1., 1., row)
        self.assertEqual(row['status'], 'EDGE')
        planes = scene()
        planes[1][68:93, 68:93][vet.R >= 8] = 0
        vet._measure(planes, 80., 80., row)
        self.assertEqual(row['status'], 'NO_SKY')

    def test_no_controls(self):
        planes = scene()
        planes[0][:] = 10
        planes[0][80, 80] = 100
        row = dict(reason='')
        a = vet._measure(planes, 80.25, 80., row)
        self.assertEqual(row['controls'], 0)
        self.assertEqual(row['psf_flag'], 'INSUFFICIENT_CONTROLS')
        self.assertTrue(np.isnan(a['model']).all())
        self.assertAlmostEqual(row['centroid_dx'], -.25)

    def test_shared_frames(self):
        from roman_datamodels import datamodels
        from test_dia_full import synthetic_pair
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic_pair(root)
            pair = ['A_cal.asdf', 'B_cal.asdf']
            (root/'alias_cal.asdf').symlink_to(root/pair[0])
            (root/'r0105403003001001008_0002_wfi17_f062_cal.asdf').touch()
            selected = pd.DataFrame(dict(id=['one','two'], ra=[359.9999, .01], dec=[20.,20.]))
            def frame(dm, info):
                info.update(mjd=dm.meta.exposure.start_time.mjd, detector='WFI01',
                            reason='quality_unknown_or_bad')
                return [dm.data, dm.err, dm.dq, dm.dq2]
            with patch.object(vet.roman_target, 'frame', frame), \
                    patch.object(datamodels, 'open', wraps=datamodels.open) as opened:
                df = vet.inspect(root, selected, dict(band='F158', settings=dict(pair=pair)), root)
                self.assertEqual(opened.call_count, 2)
            self.assertEqual(df.role.tolist(), ['A','A','B','B'])
            self.assertEqual(df.status.tolist(), ['HOLD','NO_COVERAGE']*2)
            self.assertTrue(df.quality_unknown_or_bad.all())
            self.assertEqual(df.stamp.iloc[1], '')
            with np.load(root/df.stamp.iloc[0]) as z:
                self.assertEqual(set(z.files), {'image','mask','model','residual'})
                self.assertEqual({v.shape for v in z.values()}, {(25,25)})


def sample(project, run, local, out):
    from roman_detector import offline
    offline()
    out.mkdir()
    run = project/run
    selected = pd.read_csv(run/'Rank.csv', nrows=10)
    meta = json.loads((run/'run.json').read_text())
    df = vet.inspect(project/local, selected, meta, out)
    df.to_csv(out/'Native.csv', index=False, mode='x')
    print(out, df.shape, df.columns.tolist())
    print(df.groupby(['role','status','psf_flag','quality_unknown_or_bad']).size())
    print(df.groupby('role').file.nunique(), df.controls.value_counts())
    assert len(df) == len(selected)*df.file.nunique() and not df.duplicated(['id','file']).any()
    assert set(df.role) >= {'A','B'} and not df.error.any()
    for name in df.stamp[df.stamp != '']:
        with np.load(out/name, allow_pickle=False) as z:
            assert set(z.files) == {'image','mask','model','residual'}
            assert {v.shape for v in z.values()} == {(25,25)} and z['mask'].dtype == bool
            valid = ~z['mask']
            np.testing.assert_allclose(z['residual'][valid], (z['image']-z['model'])[valid])
    print('Verified stamps:', (df.stamp != '').sum())


if __name__ == '__main__':
    if sys.argv[1:2] == ['--sample']:
        sample(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
