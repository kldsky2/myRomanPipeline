import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import roman_project as project


class OfficialFirst(unittest.TestCase):
    def test_secondary_failure(self):
        with tempfile.TemporaryDirectory() as work:
            base=Path(work)
            out=base/'output'
            cfg=dict(local=base/'L2',l4=base/'L4',out=out,ra=10,dec=1,radius=3,
                     photometry=dict(primary='official',secondary='crowdscope'))
            def fake(cmd,**kwargs):
                if 'crowdscope' in cmd:
                    self.assertTrue((out/'primary/photometry.csv').exists())
                    return SimpleNamespace(returncode=1)
                self.assertIn('reference',cmd)
                folder=out/'primary';(folder/'official').mkdir(parents=True)
                (folder/'summary.json').write_text(json.dumps(dict(status='COMPLETE')))
                (folder/'photometry.csv').write_text('label,psf_flags\n32,0\n')
                (folder/'official/availability.csv').write_text('file,status,rows\na,archive,1\n')
                return SimpleNamespace(returncode=0)
            with patch.object(project.subprocess,'run',side_effect=fake):
                self.assertEqual(project.official_first(cfg,False),2)
            report=project.read(out/'workflow.json')
            self.assertEqual([report[k] for k in ('status','primary','secondary')],['PARTIAL','COMPLETE','FAILED'])
            self.assertEqual(project.table(out/'primary/photometry.csv')[0]['label'],'32')

    def test_no_implicit_rerun(self):
        with tempfile.TemporaryDirectory() as work:
            f=Path(work)/'recipe.json'
            cfg=dict(task='counterpart',ra=1,dec=2,local='.',out='out',photometry=dict(primary='official'))
            f.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):project.recipe(f)
            cfg['photometry']['prefer_existing']=False
            f.write_text(json.dumps(cfg))
            self.assertNotIn('l4',project.recipe(f))
