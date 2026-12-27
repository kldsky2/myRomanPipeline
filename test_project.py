import unittest, tempfile, sys, json, subprocess
from pathlib import Path

CLI = Path(__file__).resolve().with_name('roman.py')

class Project(unittest.TestCase):
    def test_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'inputs').mkdir()
            def plan(**kwargs):
                (root/'task.json').write_text(json.dumps(kwargs))
                return subprocess.run([sys.executable,'-B',str(CLI),'run','task.json','--plan'],cwd=root,text=True,capture_output=True)
            task=dict(task='counterpart',ra=12,dec=-3,local='inputs',l4='inputs',out='result')
            a=plan(**task)
            self.assertEqual(a.returncode,0,a.stderr)
            self.assertIn('phot',json.loads(a.stdout)['steps'])
            self.assertFalse((root/'result').exists())
            for bad in [dict(ra=360),dict(local='missing'),dict(download=True),dict(task='sh'),dict(filters=['--archive']),dict(out='.'),dict(ra=True)]:
                self.assertNotEqual(plan(**{**task,**bad}).returncode,0)

    def test_scene_blank(self):
        try:
            from roman_datamodels.datamodels import ImageModel
            import photutils
        except ImportError:
            self.skipTest('Needs Roman models and photutils')
        import hashlib, numpy as np
        from astropy.table import Table
        from ris_products import save_ris,inspect_run
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'sim'
            m=ImageModel.create_fake_data(shape=(720,720))
            m.data[:]=np.random.default_rng(19).normal(.3,.02,m.data.shape)
            m.err[:]=.02
            m.meta.photometry.conversion_megajanskys=.7
            m.meta.photometry.pixel_area=2.7e-13
            ra,dec=m.meta.wcs(360.,360.)
            cmd=[sys.executable,'-B',str(CLI),'planning']
            subprocess.check_call(cmd+['scene',str(ra),str(dec),'--band','F062','--magnitudes','22','--out',str(folder)])
            truth=Table(dict(source_id=[1],x=[360.],y=[360.],counts=[100.]))
            truth.write(folder/'truth.ecsv')
            save_ris(m,dict(simcatobj=truth.as_array()),folder/'simulation.asdf','engineering')
            cfg=dict(band='F062',sca=1,level=2)
            report=inspect_run(folder,cfg)
            report.update(level=2,arguments=cfg,last_stage='readback',scene_sha256=hashlib.sha256((folder/'scene.ecsv').read_bytes()).hexdigest())
            (folder/'planning.json').write_text(json.dumps(report))
            dest=Path(tmp)/'blank'
            subprocess.check_call(cmd+['blank','--input',str(folder),'--out',str(dest),'--near','1'])
            b=json.loads((dest/'planning.json').read_text())
            self.assertGreater(b['positions'],20)
            self.assertEqual(b['rows'],b['positions']*6)

    def test_holdout(self):
        import numpy as np
        from astropy.table import Table
        from gaia_validation import residuals
        ref=Table(dict(RA=[1.,2.,3.],DEC=[0.]*3,source_id=[1,2,3]))
        sky=Table(dict(ra=[1.,2.,2.00001],dec=[0.]*3,row=[1,2,3],x=[1.,2.,3.],y=[0.]*3))
        why={}
        m=residuals(ref,sky,.3,why)
        self.assertEqual(len(m),1)
        self.assertEqual(list(why['reason']),['matched','multiple_detections','no_neighbor'])