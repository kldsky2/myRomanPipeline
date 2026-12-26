"""No live S3 calls. Patch only the HATS reader for the STCAL integration test."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from astropy.table import Table
from astropy.time import Time
from gaia_s3 import fetch_s3, positions, require_options


class GaiaS3(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def test_reject(self):
        for args in [('dr4',False,None,True), ('latest',False,None,True),
                     ('dr3',True,None,True),('dr3',False,1.4,True),('dr3',False,None,False)]:
            with self.assertRaises(ValueError):
                require_options(*args)
        with self.assertRaises(FileNotFoundError):
            fetch_s3(self.root,30.,45.,.1)

    def test_official(self):
        try:
            from stcal.tweakreg import _s3_catalog as s3
            from stcal.tweakreg.astrometric_utils import get_catalog
            from roman_datamodels.datamodels import ImageModel
        except ImportError:
            self.skipTest('STCAL and Roman models required')
        image=self.root/'in.asdf'
        model=ImageModel.create_fake_data(shape=(256,256))
        model.save(str(image))
        x=np.arange(10.,240.,5.)
        ra,dec=model.meta.wcs(x,x)
        raw=Table(dict(ra=ra,dec=dec,source_id=2**60+np.arange(len(x)),
                  pmra=x/10,pmdec=-x/10,parallax=x/30,ref_epoch=np.full(len(x),2016.),
                  phot_g_mean_mag=x/30+10),masked=True)
        raw['parallax'].mask[-1]=True
        epoch=Time(model.meta.exposure.start_time)
        with patch.object(s3,'_get_hats_sources',side_effect=lambda *a:raw.copy()) as read:
            official=get_catalog(30,45,epoch=epoch.decimalyear,search_radius=.5,catalog='GAIADR3_S3')
            tab,m=fetch_s3(self.root,30,45,.5,online=True)
            self.assertEqual(read.call_count,2)
            self.assertIn('stpubdata',read.call_args.args[0])
            replay,_=fetch_s3(self.root,30,45,.1,pin=m['sha256'])
            self.assertEqual(read.call_count,2)
            self.assertEqual(int(replay['source_id'][1]),2**60+1)
            output,stat=positions(replay,epoch)
            self.assertEqual(len(output),len(raw)-1)
            for k in ('ra','dec'):
                np.testing.assert_allclose(output[k.upper()],official[k],atol=1e-11,rtol=0)
            later,_=positions(replay,Time(2026.,format='decimalyear'))
            self.assertTrue(np.any(later['RA']!=output['RA']))
            np.testing.assert_array_equal(tab['ra'],raw['ra'])
            with self.assertRaises(FileNotFoundError):
                fetch_s3(self.root,30,45,.6)
            with self.assertRaises(ValueError):
                fetch_s3(self.root,30,45,.5,online=True,refresh=True,limit=2)
        cmd=[sys.executable,'-B',str(Path(__file__).with_name('roman.py').resolve()),'gaia']
        def call(*a):
            return json.loads(subprocess.check_output(cmd+list(a),cwd=self.root,text=True))
        self.assertFalse(call('versions','--backend','s3','--cache',self.root)['network_tested'])
        report=call('prepare','--backend','s3','--release','dr3','--image',str(image),
                    '--cache',str(self.root),'--pin',m['sha256'],'--out','ref','--holdout','0')
        self.assertEqual(report['candidates'],len(raw)-1)
        self.assertEqual(report['snapshot']['source'],'GAIADR3_S3')
        self.assertTrue((self.root/'ref/reference.ecsv').is_file())
        from roman_gaia import check_reference
        self.assertEqual(check_reference(self.root/'ref/reference.ecsv')['rows'],len(raw)-1)
        self.assertEqual(call('query','--backend','s3','--release','dr3','--image',image,
                              '--cache',self.root,'--out','reuse','--offline')['snapshot']['sha256'],m['sha256'])
        from stcal.tweakreg.tweakreg import _parse_refcat
        self.assertEqual(len(_parse_refcat(str(self.root/'ref/reference.ecsv'),[],None,{},epoch.decimalyear)),len(raw)-1)
        Path(m['path']).write_bytes(b'bad')
        with self.assertRaises(FileNotFoundError):
            fetch_s3(self.root,30,45,.1,pin=m['sha256'])