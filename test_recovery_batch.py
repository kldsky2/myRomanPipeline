"""Engineering-only fake Roman L2 tests, with no network or science inputs."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from astropy.table import Table, vstack
try:
    import roman_datamodels as rdm
except ImportError:
    rdm = None

import simulation_review as review
import test_simulation_review as fixture
from ris_products import save_ris


@unittest.skipIf(rdm is None, 'Needs Roman models')
class BatchTest(unittest.TestCase):
    setUp = fixture.ReviewTest.setUp

    def scene(self, count, status='PASS', missing=None):
        # Coincident positions deliberately isolate ID bookkeeping from photometry.
        base = Table.read(self.root/'scene.ecsv')
        scene = vstack([base]*count)
        truth = vstack([self.truth]*count)
        scene['source_id'] = truth['source_id'] = np.arange(1, count+1)
        if missing:
            truth.remove_row(missing-1)
        truth.write(self.root/'truth.ecsv', overwrite=True)
        scene.write(self.root/'scene.ecsv', overwrite=True)
        path = self.root/'planning.json'
        data = json.loads(path.read_text())
        data.update(objects=count, status=status, warnings=['engineering'])
        path.write_text(json.dumps(data))
        save_ris(self.m, dict(simcatobj=truth.as_array()), self.root/'simulation.asdf', 'engineering')

    def invoke(self, name, *args):
        cmd = [sys.executable, '-B', str(Path(__file__).resolve().with_name('roman.py')),
               'planning', 'recovery', '--input', str(self.root), *args, '--out', str(self.root/name)]
        return subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)

    def test_apcorr(self):
        try:
            from romancal.source_catalog._utils import get_ee_spline
        except ImportError:
            self.skipTest('Needs RomanCal')
        self.scene(1)
        from roman_datamodels.datamodels import ApcorrRefModel
        m=ApcorrRefModel.create_fake_data()
        m.data['F062']=dict(ee_radii=np.arange(1,7)*.2,ee_fractions=np.linspace(.2,.9,6),
                            ap_corrections=None,sky_background_rin=None,sky_background_rout=None)
        ref=self.root/'example.asdf'
        m.save(str(ref))
        proc=self.invoke('ee','--all-sources','--growth-plot','--apcorr',str(ref))
        self.assertTrue((self.root/'ee/growth.pdf').is_file(),proc.stderr)
        self.assertEqual(proc.returncode,0,proc.stderr)
        with (self.root/'ee/summary.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertTrue(0<float(rows[4]['ee'])<1)
        self.assertAlmostEqual(float(rows[4]['ee_diagnostic_ratio']),float(rows[4]['diagnostic_ratio'])/float(rows[4]['ee']))
        self.assertFalse(rows[19]['ee'])

    def test_shared_product(self):
        self.scene(25)
        out = self.root/'many'
        out.mkdir()
        o = argparse.Namespace(task='recovery', input=self.root, out=out, scene=None,
                               source_id=None, all_sources=True, sky=None)
        with patch.object(rdm, 'open', wraps=rdm.open) as opened, \
                patch.object(review, 'image_stats', wraps=review.image_stats) as stats:
            result = review.measure(o)
        opened.assert_called_once()
        stats.assert_called_once()
        self.assertEqual(result['failed_ids'], [])
        with (out/'summary.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 500)
        self.assertEqual(len({(row['source_id'], row['r_outer_pix']) for row in rows}), 500)
        single = self.invoke('single', '--source-id', '1')
        self.assertEqual(single.returncode, 0, single.stderr)
        expected = Table.read(self.root/'single/recovery.csv', format='ascii.csv')
        np.testing.assert_array_equal([float(row['net_sum_DN_s']) for row in rows],
                                      np.tile(expected['net_sum_DN_s'], 25))

    def test_two_skies(self):
        self.scene(2)
        proc = self.invoke('batch', '--all-sources', '--sky', '21', '30', '--sky', '25', '40')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = self.root/'batch'
        with ZipFile(out/'recovery.zip') as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn('summary.csv', archive.namelist())
            self.assertFalse(any(x.endswith(('.pdf', '.png')) for x in archive.namelist()))
        rows = Table.read(out/'summary.csv', format='ascii.csv')
        self.assertEqual(len(rows), 80)
        second = rows[rows['sky_index'] == 2]
        np.testing.assert_allclose(second['delta_net_nJy'], second['predicted_delta_nJy'], atol=1e-8)
        self.assertEqual(rows['aperture_status'][19], 'MASKED')
        self.assertEqual(rows['source_status'][19], 'CLEAR')
        self.assertAlmostEqual(rows['nearest_mask_pix'][0], 8.)
        self.assertEqual(rows['mask_pixels'][0], 1)

    def test_hold_and_missing(self):
        self.scene(3, 'HOLD', missing=2)
        proc = self.invoke('held', '--all-sources')
        self.assertNotEqual(proc.returncode, 0)
        out = self.root/'held'
        result = json.loads((out/'summary.json').read_text())
        self.assertEqual(result['failed_ids'], [2])
        self.assertEqual(result['status'], 'HOLD')
        with (out/'summary.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(not row['ratio_uncorrected'] for row in rows))
        self.assertEqual(rows[20]['source_status'], 'FAILED')
        self.assertEqual(rows[-1]['source_status'], 'CLEAR')
        self.assertTrue(rows[-1]['diagnostic_ratio'])
        self.assertTrue((out/'recovery.zip').is_file())

    def test_failure_without_prior_hold(self):
        self.scene(2, missing=1)
        proc = self.invoke('partial', '--all-sources')
        self.assertNotEqual(proc.returncode, 0)
        report = json.loads((self.root/'partial/summary.json').read_text())
        self.assertEqual(report['failed_ids'], [1])
        self.assertEqual(report['results'][1]['status'], 'DIAGNOSTIC')

    def test_local_hold(self):
        self.m.dq[64, 64] = 3
        self.m.err[64, 64] = 0
        self.scene(1)
        proc = self.invoke('core', '--all-sources')
        self.assertNotEqual(proc.returncode, 0)
        out = self.root/'core'
        result = json.loads((out/'summary.json').read_text())['results'][0]
        self.assertEqual(result['product_status'], 'PASS')
        self.assertEqual(result['source_status'], 'HOLD')
        self.assertEqual(result['excluded_11'], 1)
        pixels = Table.read(out/'source_1/sky_1/mask_pixels.ecsv')
        self.assertEqual(len(pixels), 2)
        self.assertAlmostEqual(pixels['distance_pix'][0], 0.)
        self.assertTrue(pixels['core_11'][0])

    def test_invalid_options(self):
        self.scene(1)
        for args in [('--sky', '20', '30'), ('--source-id', '1', '--all-sources')]:
            proc = self.invoke('bad'+args[0], *args)
            self.assertNotEqual(proc.returncode, 0)