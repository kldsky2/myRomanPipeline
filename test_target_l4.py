"""Offline unit tests; set TARGET_L4 and TARGET_OUT for a read-only cache audit."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

import target_l4 as overlay


class Projection(unittest.TestCase):
    def test_frame_and_grid(self):
        center = SkyCoord(359.99999, 72, unit='deg')
        sky = center.spherical_offsets_by(np.array([3, .2, -.4])*u.arcsec,
                                          np.array([0, .4, -.4])*u.arcsec)
        table = pd.DataFrame(dict(label=[7, 4, 9, 2], ra=[np.nan, *sky.ra.deg],
                                  dec=[0, *sky.dec.deg]), index=[11, 12, 13, 14])
        candidates = pd.DataFrame(dict(id=['A', 'B'], ra=[center.ra.deg, 10], dec=[72, 12]))
        file = '/unused/r0105403003001001008_0001_wfi16_f062_cal.asdf'
        cat = Path('local')/Path(file).name.replace('_cal.asdf', '_cat.parquet')
        base = dict(id='A', file=file, band='F062', detector='WFI16', stamp='stamps/a.npy', status='HOLD')
        phot = pd.DataFrame([base, dict(base, id='B'), dict(base, stamp=''),
                             dict(base, file=file.replace('_0001_', '_0002_')),
                             dict(base, detector='WFI17'), dict(base, band='F158'),
                             dict(base, file=file.replace('wfi16', 'wfi17'), detector='WFI17')])
        run = json.dumps(dict(stamp_size=5, stamp_arcsec_per_pixel=.2))
        with (patch.object(Path, 'read_text', return_value=run),
              patch.object(pd, 'read_csv', side_effect=[candidates, phot]),
              patch.object(Path, 'is_file', return_value=True),
              patch.object(Path, 'rglob', return_value=[cat]),
              patch.object(overlay.phot_official, 'read_l4', return_value=table) as reader):
            result = overlay.project(Path('local'), Path('cache'))
        reader.assert_called_once_with(cat.resolve(), Path(Path(file).name), {})
        self.assertEqual(result.status.tolist(), ['OK', 'OK', 'NO_SOURCE', 'NO_STAMP',
                                                  'NO_MATCH', 'MISMATCH', 'MISMATCH', 'NO_MATCH'])
        self.assertEqual(result.source_row[:2].tolist(), [2, 3])
        self.assertEqual(result.source_id[:2].tolist(), ['9', '2'])
        np.testing.assert_allclose(result.loc[:1, ['x', 'y']], [[1, 4], [4, 0]], atol=1.e-8)
        self.assertTrue(result.loc[2:, ['x', 'y']].isna().all().all())
        self.assertEqual(result.file.iloc[0], file)

    @unittest.skipUnless(os.getenv('TARGET_L4') and os.getenv('TARGET_OUT'), 'optional local cache')
    def test_cache(self):
        out = Path(os.environ['TARGET_OUT'])
        result = overlay.project(Path(os.environ['TARGET_L4']), out)
        phot = pd.read_csv(out/'Photometry.csv')
        keys = ['id', 'band', 'file']
        frames = result.drop_duplicates(keys)
        self.assertCountEqual(frames[keys].itertuples(index=False), phot[keys].itertuples(index=False))
        ok = result[result.status == 'OK']
        print('Rows:', len(result), 'Frames:', len(frames), 'files:', frames.file.nunique(), 'catalogs:',
              frames.catalog.replace('', np.nan).nunique(), 'input:', phot.status.value_counts().to_dict())
        print(frames.status.value_counts(), frames.groupby(['id', 'status']).size(), ok.groupby('id').size())
        print('Missing:', [Path(f).name for f in frames[frames.status == 'NO_MATCH'].file.unique()])
        for file, group in ok.groupby('file'):
            self.assertEqual(group.catalog.map(lambda p: Path(p).name).unique().tolist(),
                             [Path(file).name.replace('_cal.asdf', '_cat.parquet')])
        print('Sources:', len(ok), 'unique catalog rows:', len(ok.drop_duplicates(['catalog', 'source_row'])))
        self.assertTrue(result.loc[result.status != 'OK', ['x', 'y']].isna().all().all())
        self.assertFalse(ok.duplicated(keys+['source_row']).any())
        self.assertNotIn('CATALOG_ERROR', result.status.values, result.reason.unique())
        run = json.loads((out/'run.json').read_text())
        mid = (run['stamp_size']-1)/2
        scale = run['stamp_arcsec_per_pixel']*u.arcsec
        centers = pd.read_csv(out/'Candidates.csv', float_precision='round_trip').set_index('id')
        for key, group in ok.groupby('id'):
            c = centers.loc[key]
            sky = SkyCoord(c.ra, c.dec, unit='deg').spherical_offsets_by(
                (mid-group.x.to_numpy())*scale, (group.y.to_numpy()-mid)*scale)
            err = sky.separation(SkyCoord(group.ra, group.dec, unit='deg')).arcsec
            print(key, 'max round-trip arcsec:', err.max())
            self.assertLess(err.max(), 1.e-7)


if __name__ == '__main__':
    unittest.main()
