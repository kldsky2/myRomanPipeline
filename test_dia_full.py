"""Offline synthetic WFI pair, no downloads or calibration context."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from dia_full import unique
from roman_dia import main
from test_dia import fixture


def synthetic_pair(root):
    from astropy.coordinates import ICRS
    from astropy.modeling import models as M
    from astropy.time import Time
    from gwcs import WCS as GWCS, coordinate_frames as cf
    from roman_datamodels.datamodels import ImageModel
    rng = np.random.default_rng(153)
    y,x = np.indices((145,145))
    scale = .11/3600
    conv = 1e15*np.deg2rad(scale)**2
    for i,name in enumerate(('A','B')):
        with ImageModel.create_fake_data(shape=x.shape) as m:
            m.meta.instrument.optical_element = 'F158'
            m.meta.exposure.type = 'WFI_IMAGE'
            m.meta.exposure.start_time = Time(60000.+i,format='mjd',scale='utc')
            steps = ('assign_wcs dark dark_decay dq_init flat_field flux linearity '
                     'outlier_detection photom source_catalog ramp_fit refpix '
                     'saturation skymatch tweakreg wfi18_transient')
            m.meta.cal_step = dict.fromkeys(steps.split(),'INCOMPLETE')
            m.meta.cal_step.assign_wcs = m.meta.cal_step.flux = 'COMPLETE'
            cx,cy = 72+3*i,72-2*i
            transform = ((M.Shift(-cx) & M.Shift(-cy)) | (M.Scale(-scale) & M.Scale(scale)) |
                         M.Pix2Sky_TAN() | M.RotateNative2Celestial(359.9999,20,180))
            m.meta.wcs = GWCS(transform,input_frame=cf.Frame2D(name='detector'),
                              output_frame=cf.CelestialFrame(reference_frame=ICRS(),name='sky'))
            image = rng.normal(10,1,x.shape)
            for dx in range(-48,49,12):
                for dy in range(-48,49,12):
                    delta = {(0,0):500, (12,0):-400, (-24,0):900}.get((dx,dy),0)
                    g = np.exp(-.5*((x-cx-dx)**2+(y-cy-dy)**2)/.75**2)
                    image += (1200+i*delta)*g/g.sum()
            m.data[:] = image/conv
            m.err[:] = 1/conv
            m.dq[:] = m.dq2[:] = 0
            if i: m.dq2[cy,cx-24] = 1
            m.save(root/f'{name}_cal.asdf')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Write a synthetic ASDF pair in a new directory')
    parser.add_argument('--fixture',type=Path,required=True)
    folder = parser.parse_args().fixture
    folder.mkdir()
    synthetic_pair(folder)


class FullFrame(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/'result'
        self.args = ['search','--pair',str(self.root/'e0.fits'),str(self.root/'e2.fits'),'--out',str(self.out)]

    def test_reverse_display_registration(self):
        from dia_full import aligned_reverse
        stamp = np.zeros((27,27))
        stamp[13,13] = 1
        for dx,dy in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]:
            panel = aligned_reverse(stamp,dx,dy)
            self.assertEqual(panel.shape,(25,25))
            self.assertEqual(panel[12+dy,12+dx],1)

    def test_modes(self):
        for args in [[],['30'],['30','20','--full-frame'],['--full-frame','--partial-forced'],
                     ['--full-frame','--search-radius','3']]:
            with self.assertRaises(SystemExit): main(['search']+args+self.args[1:])
            self.assertFalse(self.out.exists())

    def test_signs(self):
        peak = dict(x=2,y=3,sign='+',score=9,tile=1,margin=8)
        rows = unique([peak,dict(peak,tile=2,x=3,margin=15),dict(peak,sign='-',score=-8)])
        self.assertEqual([(r['tile'],r['sign']) for r in rows],[(2,'+'),(1,'-')])

    def test_failure_log(self):
        fixture(self.root)
        with patch('dia_full.sfft',side_effect=ValueError('no training')), self.assertRaises(SystemExit) as cm:
            main(self.args+['--full-frame','--size','105'])
        self.assertEqual(cm.exception.code,1)
        self.assertTrue(pd.read_csv(self.out/'Rank.csv').empty)
        self.assertTrue(pd.read_csv(self.out/'tiles.csv').AB_error.str.contains('no training').all())
        self.assertFalse(fits.getdata(self.out/'coverage.fits').any())

    def test_disjoint(self):
        fixture(self.root)
        fits.setval(self.root/'e2.fits','CRVAL1',value=31.)
        with self.assertRaises(SystemExit) as cm:
            main(self.args+['--full-frame'])
        self.assertEqual(cm.exception.code,1)
        self.assertIn('No common',json.loads((self.out/'run.json').read_text())['reason'])

    @unittest.skipUnless(importlib.util.find_spec('sfft_rapid_crowded'),'Optional IPAC wrapper')
    def test_one_direction(self):
        from roman_dia import sfft
        fixture(self.root)
        def only_reverse(ref,sci,valid,half):
            if ref.max()<sci.max(): raise ValueError('forward unavailable')
            return sfft(ref,sci,valid,half)
        with patch('dia_full.sfft',side_effect=only_reverse):
            main(self.args+['--full-frame','--size','151','--threshold','15'])
        self.assertEqual(json.loads((self.out/'run.json').read_text())['status'],'PARTIAL')
        self.assertEqual(set(pd.read_csv(self.out/'Rank.csv').match),{'BA only'})
        self.assertEqual(set(np.unique(fits.getdata(self.out/'coverage.fits'))),{0,2})

    @unittest.skipUnless(importlib.util.find_spec('sfft_rapid_crowded'),'Optional IPAC wrapper')
    def test_asdf_overlap(self):
        synthetic_pair(self.root)
        main(['search','--pair',str(self.root/'A_cal.asdf'),str(self.root/'B_cal.asdf'),
              '--full-frame','--size','105','--threshold','12','--out',str(self.out)])
        info = json.loads((self.out/'run.json').read_text())
        self.assertEqual(info['status'],'EXPLORATORY')
        self.assertTrue(info['settings']['fwhm_defaulted'])
        self.assertGreater(info['tiles'],1)
        self.assertGreater(info['raw_peaks']['AB'],info['unique_peaks']['AB'])
        t = pd.read_csv(self.out/'Rank.csv')
        self.assertTrue(t.max_abs_score.is_monotonic_decreasing)
        c,h = fits.getdata(self.out/'coverage.fits',header=True)
        w = WCS(h)
        x,y = w.world_to_pixel_values(359.9999,20)
        self.assertEqual(c[round(float(y)),round(float(x))-24],0)
        for dx,sign in [(0,1),(12,-1)]:
            hit = t[np.hypot(t.x-x-dx,t.y-y)<1.1]
            self.assertEqual(len(hit),1)
            r = hit.iloc[0]
            self.assertGreater(r.ab_delta_njy*sign,0)
            self.assertLess(r.ba_delta_njy*sign,0)
            np.testing.assert_allclose(w.pixel_to_world_values(r.x,r.y),[r.ra,r.dec],atol=1e-8)
        self.assertTrue((self.out/'Atlas.pdf').read_bytes().startswith(b'%PDF'))
