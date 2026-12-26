"""Small offline regressions for Gaia reference propagation."""
import json
import unittest

import numpy as np
from astropy import units as u
from astropy.coordinates import get_body_barycentric
from astropy.table import Table
from astropy.time import Time

from gaia_motion import propagate


START = Time(2026., format='jyear', scale='tcb')


def sample():
    return Table(dict(source_id=np.arange(4, dtype='i8') + 4056831429819629824,
                      ra=[359.9999, 10., 10., 10.], dec=[60., 0., 0., 0.],
                      ref_epoch=[2016., 2017.5, 2026., 2027.],
                      pmra=[100.] * 4, pmdec=[0., 0., 0., -100.]), masked=True)


class TestMotion(unittest.TestCase):
    def test_motion(self):
        t = sample()
        t['pmra'].unit = u.mas / u.yr
        out, stats = propagate(t, 'dr4', START.tt)
        np.testing.assert_array_equal(out['source_id'], t['source_id'])
        np.testing.assert_allclose(out['RA'], [(359.9999 + 2/3600) % 360,
                                   10 + .85/3600, 10, 10 - .1/3600], atol=1e-10, rtol=0)
        self.assertAlmostEqual(out['DEC'][3], .1/3600, places=10)
        self.assertEqual(t['ra'][0], 359.9999)
        self.assertNotIn('ra', out.colnames)
        self.assertIsNone(out['RA'].unit)
        self.assertEqual(stats['n_pm_only'], 4)
        json.dumps(stats, allow_nan=False)

    def test_masks_duplicates_and_empty(self):
        t = sample()
        t['source_id'][1] = t['source_id'][0]
        t['pmra'].mask[2] = True
        t['pmdec'][3] = np.nan
        out, stats = propagate(t, 'dr3', START)
        self.assertEqual(len(out), 0)
        self.assertEqual(stats['rejected']['duplicate_id'], 2)
        self.assertEqual(stats['rejected']['missing_pm'], 2)
        self.assertEqual(len(propagate(t[:0], 'dr3', START)[0]), 0)

    def test_parallax_sign_and_fallback(self):
        t = sample()
        t['ra'] = t['dec'] = t['pmra'] = t['pmdec'] = 0.
        t['parallax'] = [100., -1., 0., 2.]
        t['parallax'].mask[3] = True
        t['radial_velocity'] = [30.] * 4
        out, stats = propagate(t, 'dr3', START)
        _, y, z = get_body_barycentric('earth', START, ephemeris='builtin').xyz.to_value(u.au)
        self.assertAlmostEqual(((out['RA'][0]+180) % 360-180)*3.6e6, -100*y, delta=.01)
        self.assertAlmostEqual(out['DEC'][0]*3.6e6, -100*z, delta=.01)
        np.testing.assert_array_equal(out['DEC'][1:], 0.)
        self.assertEqual(stats['n_parallax'], 1)
        self.assertEqual(stats['n_radial_velocity'], 1)
        off, _ = propagate(t, 'dr3', START, parallax=False)
        np.testing.assert_array_equal(off['DEC'], 0.)

    def test_dr3_quality(self):
        t = sample()
        t['duplicated_source'] = [False, True, False, False]
        t['non_single_star'] = [0, 0, 4, 0]
        t['ruwe'] = [1.4, 1., 1., 1.]
        t['ruwe'].mask[3] = True
        out, stats = propagate(t, 'dr3', START, max_ruwe=1.4, clean=True)
        self.assertEqual(list(out['ruwe']), [1.4])
        self.assertEqual(sum(stats['rejected'].values()), 3)
        with self.assertRaises(ValueError):
            propagate(t, 'dr4', START, clean=True)

    def test_dr4_quality(self):
        t = sample()
        t['astrometry_origin'] = ['all_source_astrometry'] * 3 + ['unknown']
        t['blended'] = [0, 2, 0, 0]
        t['unreliable_astrometry'] = ['false', 'false', 'true', 'false']
        out, stats = propagate(t, 'dr4', START, clean=True)
        self.assertEqual(list(out['source_id']), [t['source_id'][0]])
        json.dumps(stats, allow_nan=False)
        t['blended'].mask[0] = True
        self.assertEqual(len(propagate(t, 'dr4', START, clean=True)[0]), 0)

    def test_validation(self):
        t = sample()
        for kw in [dict(clean=True), dict(max_ruwe=1.4), dict(max_ruwe=np.nan)]:
            with self.assertRaises(ValueError):
                propagate(t, 'dr3', START, **kw)
        for release, epoch in [('dr2', START), ('dr3', Time([START])), ('dr3', 2026.)]:
            with self.assertRaises(ValueError):
                propagate(t, release, epoch)
        t['source_id'] = t['source_id'].astype(float)
        with self.assertRaises(ValueError):
            propagate(t, 'dr3', START)


if __name__ == '__main__':
    unittest.main()
