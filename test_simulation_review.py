"""Finite-aperture engineering tests; no simulated exposure or reference downloads."""
import sys, tempfile, subprocess, json, unittest
from pathlib import Path
import numpy as np
from astropy.table import Table
from ris_phase1 import point
from ris_products import save_ris


class ReviewTest(unittest.TestCase):
    def setUp(self):
        try:
            from roman_datamodels.datamodels import ImageModel
        except ImportError:
            self.skipTest('No roman_datamodels')
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.m=ImageModel.create_fake_data(shape=(128,128))
        m=self.m
        m.err[:]=0.1
        m.data[:]=np.random.default_rng(28).normal(0.3,0.03,(128,128))
        m.data[64,64]+=10
        m.meta.photometry.conversion_megajanskys=0.77
        m.meta.photometry.pixel_area=2.7e-13
        m.dq[64,72]=3
        point(*m.meta.wcs(64.,64.),'F062',22.).write(self.root/'scene.ecsv')
        self.truth=Table(dict(source_id=[1],x=[64.],y=[64.],counts=[500.]))
        self.truth.write(self.root/'truth.ecsv')
        (self.root/'planning.json').write_text(json.dumps(dict(level=2,objects=1,seed=5,arguments=dict(sca=1,band='F062'))))

    def invoke(self,mode):
        return subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('roman.py').resolve()),'planning',mode,
            '--input',str(self.root),'--out',str(self.root/mode)],cwd=self.root,capture_output=True,text=True)

    def test_ratio(self):
        save_ris(self.m,dict(simcatobj=self.truth.as_array()),self.root/'simulation.asdf','engineering')
        p=self.invoke('recovery');self.assertEqual(p.returncode,0,p.stderr)
        out=self.root/'recovery'
        r=Table.read(out/'recovery.csv',format='ascii.csv')
        self.assertAlmostEqual(r['net_nJy'][4],r['net_sum_DN_s'][4]*207.9)
        self.assertLess(r['valid_area_fraction'][9],1)
        self.assertEqual(set(Table.read(out/'flags.ecsv')['flag']),{'DO_NOT_USE','SATURATED'})
        self.assertTrue((out/'RomanISim_QA.pdf').read_bytes().startswith(b'%PDF'))
        self.assertNotEqual(self.invoke('recovery').returncode,0)

    def test_core_hold(self):
        self.m.dq[64,64]=2
        save_ris(self.m,dict(simcatobj=self.truth.as_array()),self.root/'simulation.asdf','engineering')
        p=self.invoke('review');self.assertNotEqual(p.returncode,0)
        self.assertEqual(json.loads((self.root/'review/qa.json').read_text())['status'],'HOLD')
