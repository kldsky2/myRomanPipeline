import unittest
import numpy as np
import pandas as pd
from roman_vet import screen, shape


class TestVet(unittest.TestCase):
    def test_direction(self):
        p = pd.DataFrame(dict(id=['D1','D2','D3','D4'], ab_delta_njy=[2,-10,3,np.nan],
                              ba_delta_njy=[-2,1,2,4], ab_x=1, ab_y=1, ba_x=1, ba_y=1))
        rows = screen(p)
        self.assertEqual(list(rows.pair_flag), ['OPPOSITE','ASYMMETRIC','SAME_SIGN','ONE_SIDED'])
        self.assertEqual(list(rows.bright_frame), ['B','A','?','A'])
        with self.assertRaises(ValueError):
            screen(pd.concat([p,p]))

    def test_shape(self):
        d = np.zeros((25,25))
        d[12,11] = 5
        self.assertEqual(shape(d)['dipole'], 0)
        d[12,13] = -5
        self.assertEqual(shape(d)['dipole'], 1)
        self.assertEqual(shape(d)['separation'], 2)
        d[8:17,8:17] = np.nan
        self.assertTrue(np.isnan(shape(d)['dipole']))
