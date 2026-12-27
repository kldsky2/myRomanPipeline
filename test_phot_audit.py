"""Offline unit checks and optional read-only comparison of real outputs."""
import os
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from phot_audit import match_frame


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.c = pd.DataFrame([dict(source_id='A', ra=0., dec=0., flag='OK', flux_njy=5., err_njy=1.)])
        self.t = pd.DataFrame([dict(label=42, ra=360-.075/3600, dec=0., ra_psf=.02/3600,
                                    dec_psf=0., psf_flux=5., psf_flux_err=1., psf_flags=0,
                                    warning_flags=0, image_flags=0, image_flags2=0)])

    def test_wrap_radius_and_estimator(self):
        self.assertEqual(match_frame(self.c, self.t, 'centroid', .05).status.iloc[0], 'unmatched')
        for mode, radius in [('centroid', .1), ('psf', .05)]:
            m = match_frame(self.c, self.t, mode, radius).iloc[0]
            self.assertEqual(m.label, '42')
            self.assertTrue(m.strict)
            self.assertAlmostEqual(m.ratio, 1.)

    def test_reverse_tie(self):
        sources = pd.concat([self.c, self.c.assign(source_id='B')])
        self.assertTrue(match_frame(sources, self.t, 'psf', .1).status.eq('conflict').all())

    def test_quality_and_ambiguity(self):
        for col in ['psf_flags','warning_flags','image_flags','image_flags2']:
            self.assertFalse(match_frame(self.c, self.t.assign(**{col:1}), 'psf', .1).strict.any())
        for change in [dict(flag='LOW_COVERAGE'), dict(err_njy=0.), dict(flux_njy=4.99)]:
            self.assertFalse(match_frame(self.c.assign(**change), self.t, 'psf', .1).strict.any())
        t = pd.concat([self.t, self.t.assign(label=43, ra_psf=.03/3600)])
        m = match_frame(self.c, t, 'psf', .1).iloc[0]
        self.assertTrue(m.ambiguous)
        self.assertFalse(m.strict)

    def test_unavailable_is_not_unmatched(self):
        for t, status in [(None,'no_reference'), (self.t.drop(columns='ra_psf'),'missing_coordinates'),
                          (self.t.assign(dec_psf=np.nan),'invalid_coordinates')]:
            m = match_frame(self.c, t, 'psf', .1).iloc[0]
            self.assertEqual(m.status, status)
            self.assertFalse(m.strict)

    @unittest.skipUnless(os.getenv('MATCH_OUTPUT') and os.getenv('MATCH_RUN'), 'No real output selected')
    def test_archive_regression(self):
        out, run = Path(os.environ['MATCH_OUTPUT']), Path(os.environ['MATCH_RUN'])
        m = pd.read_csv(out/'matches.csv')
        self.assertEqual(len(m), 4*len(pd.read_csv(run/'crowdscope/photometry.csv')))
        keys = ['file','estimator','radius_arcsec']
        self.assertFalse(m.duplicated(keys+['source_id']).any())
        self.assertFalse(m[m.status=='mutual'].duplicated(keys+['label']).any())
        old = pd.read_csv(run/'comparison/matches.csv')
        new = m[m.strict & (m.estimator=='centroid') & (m.radius_arcsec==.1)]
        def ratios(df):
            return df.set_index(['file','source_id','label']).ratio.sort_index()
        pd.testing.assert_series_equal(ratios(old[old.strict]), ratios(new), rtol=1e-6)
        fits = pd.read_csv(out/'competition.csv')
        self.assertTrue(fits.status.eq('ok').all())
        self.assertTrue((fits.delta_wrss>=-1e-8).all())
        for col, original in [('both_njy','original_njy'), ('neighbor_njy','original_neighbor_njy')]:
            np.testing.assert_allclose(fits[col], fits[original], rtol=1e-5, atol=.01)
        print('Frames:', len(fits), 'Strict identities:', len(new))
        print(fits.groupby('band').shift_njy.agg(['min','max']))


if __name__ == '__main__':
    unittest.main()
