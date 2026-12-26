"""Synthetic WFI/Gaia contract tests. No ESA requests or science inputs."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from astropy.table import Table
import gaia_store as store
from roman_gaia import split, check_reference, digest, exposure
from gaia_validation import residuals


class GaiaCLI(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.base=Path(td.name)

    def cli(self,*args,ok=True):
        p=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve().with_name('roman.py')),*args],
                         cwd=self.base,text=True,capture_output=True)
        self.assertEqual(p.returncode==0,ok,p.stderr+p.stdout)
        return p.stdout

    def test_guard(self):
        self.assertIsNone(json.loads(self.cli('gaia','versions'))['latest'])
        self.cli('gaia','prepare','--online','--image','m','--out','x',ok=False)
        self.cli('gaia','update','--image','m','--out','x',ok=False)
        self.cli('detector','calibrate','a','--gaia-release','dr3','--out','x',ok=False)
        self.cli('detector','calibrate','a','--full','--gaia-release','dr4','--gaia-cache','g',
                 '--abs-refcat','b','--l2','i','--out','x',ok=False)

    def test_validation(self):
        t=Table(dict(RA=np.arange(100.),DEC=np.zeros(100),source_id=np.arange(100)))
        a,b=split(t,.2)
        self.assertTrue(len(b)>10 and not set(a['source_id'])&set(b['source_id']))
        bad=self.base/'bad.ecsv'
        t['RA'][0]=np.nan
        t.write(bad)
        with self.assertRaises(ValueError):
            check_reference(bad)
        d=Table(dict(ra=[1.,1.00001,2.00001],dec=[0.]*3,row=[0,1,2],x=[2.,3.,4.],y=[0.]*3))
        z=residuals(t[1:3],d,.2)
        self.assertEqual(len(z),1)
        self.assertAlmostEqual(z['east_mas'][0],36.,places=4)

    def test_full_contract(self):
        try:
            from roman_datamodels.datamodels import ImageModel
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('Needs RDM and pyarrow')
        m=ImageModel.create_fake_data(shape=(1200,1200))
        image=self.base/'source.asdf'
        m.save(str(image))
        x,y=np.meshgrid(np.arange(80.,1170.,60.),np.arange(80.,1170.,60.))
        x,y=x.ravel(),y.ravel()
        ra,dec=m.meta.wcs(x,y)
        raw=Table(dict(source_id=np.arange(len(x))+2**59,ra=ra,dec=dec,ref_epoch=np.full(len(x),2016.),
                       pmra=np.zeros(len(x)),pmdec=np.zeros(len(x))))
        for name in ('dr3','dr4'):
            with patch.object(store,'_probe',return_value=dict(status='available',fields=raw.colnames)), \
                 patch.object(store,'_tap',return_value=raw.copy()):
                _,snap=store.fetch(self.base,name,30.,45.,.5,online=True)
            run=self.base/name
            text=self.cli('gaia','prepare','--image',image,'--cache',self.base,'--release',name,
                          '--out',run/'gaia','--pin',snap['sha256'])
            g=json.loads(text)
            self.assertEqual(g['status'],'READY')
            self.assertGreater(g['held_out'],10)
            self.assertEqual(len(raw),g['held_out']+g['candidates'])
            ref=check_reference(run/'gaia/reference.ecsv')
            self.assertEqual(ref['rows'],g['candidates'])
            try:
                from stcal.tweakreg.tweakreg import _parse_refcat
            except ImportError:
                pass
            else:
                readback=_parse_refcat(str(run/'gaia/reference.ecsv'),[],None,{},2020.)
                self.assertEqual(len(readback),ref['rows'])
            cat=run/'local_cat.parquet'
            pq.write_table(pa.table(dict(x_psf=x,y_psf=y)),cat)
            out=run/'local_cal.asdf'
            out.write_bytes(image.read_bytes())
            # A mock audit tests the evaluator, not an actual ExposurePipeline fit.
            (run/'audit.json').write_text(json.dumps(dict(status='RETURNED',gaia=g,reference=ref,
                image_sha256=digest(out),catalog_sha256=digest(cat))))
        result=json.loads(self.cli('gaia','compare','--run','dr3','--other','dr4','--out','stats'))
        self.assertLess(result['common_left']['rms_mas'],.001)
        self.assertEqual(result['common_left']['matches'],g['held_out'])
        (run/'gaia/reference.ecsv').write_bytes(b'changed')
        self.cli('gaia','evaluate','--run','dr4','--out','invalid',ok=False)