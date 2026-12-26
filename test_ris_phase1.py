"""Synthetic engineering fixtures, not RomanISim exposure results."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from astropy import units as u
from astropy.table import Table, vstack
from ris_phase1 import normalize, point, add_parser
from ris_products import validate, save_ris, probe
from roman_planning import simulate, check


class SceneTests(unittest.TestCase):
    def test_units(self):
        t = point(20., 10., 'F106', 22.)
        self.assertAlmostEqual(t['F106'][0]/10**(-8.8), 1.)
        del t['source_id']
        t['F106'] *= 3631e9
        t['F106'].unit = u.nJy
        out = normalize(t, 'F106')
        self.assertEqual(out['source_id'][0], 1)
        self.assertAlmostEqual(out['F106'][0]/10**(-8.8), 1.)
        self.assertIsNone(out['F106'].unit)
        with self.assertRaises(ValueError): normalize(t, 'F106', 'maggies')

    def test_invalid(self):
        for ra, dec, mag in [(360.,0.,22.), (1.,91.,22.), (2.,0.,np.nan), (2.,0.,5000.)]:
            with self.assertRaises(ValueError): normalize(point(ra,dec,'F106',mag),'F106')

    def test_legacy(self):
        p = argparse.ArgumentParser()
        sub = p.add_subparsers()
        for fn in (simulate,check): add_parser(sub,fn)
        o = p.parse_args('simulate 100 -20 --band f158 --sca 1 --ma 1018 --seed 7 --date 2027-01-01 --catalog scene.ecsv --out simulation'.split())
        self.assertEqual((o.band,o.catalog,o.level), ('F158',Path('scene.ecsv'),2))
        self.assertEqual(p.parse_args(['check']).sca,5)


class ProductTests(unittest.TestCase):
    def setUp(self):
        try:
            from roman_datamodels.datamodels import ImageModel
        except ImportError:
            self.skipTest('Need roman_datamodels')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.im = ImageModel.create_fake_data(shape=(32,32))
        self.im.err[:]=1.
        self.scene = point(*self.im.meta.wcs(16.,16.), 'F062', 22.)
        self.truth = Table(dict(source_id=[1],x=[16.],y=[16.],counts=[100.]))

    def verify(self):
        return validate(self.im,self.scene,self.truth,1,'F062')

    def test_roundtrip_cli(self):
        import asdf
        probe(self.root, 'engineering')
        path = self.root/'simulation.asdf'
        extras = dict(simcatobj=self.truth.as_array(), wcs=self.im.meta.wcs, sentinel=17)
        save_ris(self.im._instance,extras,path,'engineering')
        with self.assertRaises(FileExistsError): save_ris(self.im,extras,path,'engineering')
        with asdf.open(path) as af:
            self.assertEqual(af['romanisim']['sentinel'],17)
            self.assertEqual(af['roman']['meta']['filename'],path.name)
        scene = self.root/'scene.ecsv'
        self.scene.write(scene)
        self.truth.write(self.root/'truth.ecsv')
        config = dict(arguments=dict(sca=1,band='F062',level=2),scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest())
        (self.root/'planning.json').write_text(json.dumps(config))
        cmd = [sys.executable,'-B',str(Path(__file__).with_name('roman.py')),'planning','check','--run',str(self.root)]
        proc = subprocess.run(cmd,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual(json.loads(proc.stdout)['status'],'PASS')
        self.assertEqual(len(list(self.root.iterdir())),4)

    def test_coverage(self):
        self.scene = vstack([self.scene,self.scene]); self.scene['source_id'][1] = 2
        with self.assertRaises(ValueError): self.verify()
        self.truth = vstack([self.truth,self.truth])
        with self.assertRaises(ValueError): self.verify()
        self.truth['source_id'][0] = 2
        self.assertEqual(self.verify()['status'],'PASS')
        del self.truth['source_id']
        with self.assertRaises(KeyError): self.verify()

    def test_truth(self):
        for key, val in [('counts',0.), ('x',32.), ('y',np.nan)]:
            old = self.truth[key][0]; self.truth[key][0] = val
            with self.assertRaises(ValueError): self.verify()
            self.truth[key][0] = old
        self.truth['x'][0] += 2
        self.assertEqual(self.verify()['status'],'HOLD')

    def test_local(self):
        for array, value in [(self.im.dq,2),(self.im.err,np.nan),(self.im.data,np.inf)]:
            prior = array[17,16]
            array[17,16] = value
            self.assertEqual(self.verify()['status'],'HOLD')
            array[17,16] = prior


if __name__ == '__main__':
    unittest.main()