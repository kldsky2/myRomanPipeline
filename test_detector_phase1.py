"""Offline engineering tests; never run a CRDS pipeline or contact a catalog."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from importlib.util import find_spec
import numpy as np
import roman_detector as cli
import detector_diagnostics as d
from detector_official import config


class Detector(unittest.TestCase):
    def setUp(self):
        ctx = tempfile.TemporaryDirectory()
        self.addCleanup(ctx.cleanup)
        self.root = Path(ctx.name)

    def invoke(self,*args):
        cli.main(list(map(str,args)))

    def test_ramp(self):
        f=self.root/'r.npz'; out=self.root/'r.json'
        np.savez(f,data=np.array([[[100,2]],[[3,4]]],np.uint16),read_pattern=[[1,2],[3,4]],frame_time=2,nresultants=3)
        self.invoke('ramp',f,'--pixel',0,0,'--pixel',1,0,'--out',out,'--threshold',4)
        r=json.loads(out.read_text())['ramp']
        self.assertEqual(r['samples'][0]['delta'],[-97])
        self.assertEqual(r['samples'][1]['first']['threshold']['read_span_s'],[6,8])
        self.assertEqual(r['timing']['groups'][1]['mean_s'],7)
        self.assertTrue(r['timing']['count_mismatch'])

    def test_hold(self):
        self.assertEqual(d.timing(dict(data=np.ones((2,2,2)),read_pattern=[[1]],frame_time=3))['status'],'HOLD')

    def test_coords(self):
        self.assertEqual(d.convert((4096,4096),(4088,4088),(0,1),True),[4,5])
        with self.assertRaises(ValueError):d.convert((16,16),(8,8),(4,4))

    def test_dq(self):
        f=self.root/'r.npz'; out=self.root/'q.json'
        np.savez(f,dq=np.array([[3]],np.uint32),dq2=np.array([[2]],np.uint32))
        self.invoke('dq',f,'--out',out,'--pixel',0,0)
        q=json.loads(out.read_text())['dq']
        if find_spec('roman_datamodels') is None:
            self.assertEqual(q['dq']['bit_names']['2'],'UNKNOWN_2')
            self.assertEqual(q['dq2']['bit_names']['2'],'UNKNOWN_2')
            self.assertEqual(d.decode(128,'groupdq'),['UNKNOWN_128'])
            return
        self.assertEqual(q['dq']['bit_names']['2'],'SATURATED')
        self.assertEqual(q['dq2']['bit_names']['2'],'UNKNOWN_2')
        self.assertEqual(d.decode(128,'groupdq'),['WFI18_TRANSIENT'])

    def test_config(self):
        a=SimpleNamespace(full=False,save_steps=['rampfit'],grow=[0],backup=1,abs_refcat=None)
        self.assertTrue(config(a,cli.local)['source_catalog']['skip'])
        a.full=True
        with self.assertRaises(ValueError):config(a,cli.local)
        a.abs_refcat=self.root/'stars.ecsv';a.abs_refcat.touch()
        self.assertFalse(config(a,cli.local)['tweakreg']['skip'])

    def test_compare(self):
        import asdf
        from astropy.modeling.models import Shift
        from gwcs import WCS
        from gwcs.coordinate_frames import Frame2D,CelestialFrame
        from astropy.coordinates import ICRS
        a,b,out=[self.root/n for n in ('a.asdf','b.asdf','diff.json')]
        for i,path in enumerate((a,b)):
            w=WCS(Shift(10+i*.001)&Shift(20),input_frame=Frame2D(),output_frame=CelestialFrame(reference_frame=ICRS()))
            meta=dict(wcs=w,instrument=dict(detector='WFI01',optical_element='F106'),exposure=dict(start_time='2020-01-01',type='WFI_IMAGE'))
            asdf.AsdfFile(dict(roman=dict(meta=meta,data=np.array([[1.,np.nan],[i,2 if i else np.nan]]),dq=np.full((2,2),1-i,np.uint32)))).write_to(path)
        self.invoke('compare',a,b,'--out',out,'--sky',10,20,'--fixture')
        r=json.loads(out.read_text())
        self.assertEqual(r['arrays']['data']['different'],2)
        self.assertEqual(r['arrays']['dq']['max_abs'],1)
        self.assertEqual(r['wcs']['finite'],81)
        self.assertAlmostEqual(r['wcs']['delta_xy'][0],-.001)

    @unittest.skipUnless(find_spec('romancal'),'RomanCal unavailable')
    def test_official(self):
        cli.offline()
        import roman_datamodels.datamodels as dm
        m=dm.ScienceRawModel.create_fake_data(shape=(3,12,12))
        m.meta.exposure.read_pattern=[[1],[2,3],[4,5]]
        m.meta.exposure.frame_time=2.
        m.meta.exposure.nresultants=3
        m.data[:]=10;m.data[:,6,6]=[10,90,110]
        mask=dm.MaskRefModel.create_fake_data(shape=(12,12))
        sat=dm.SaturationRefModel.create_fake_data(shape=(12,12))
        mask.dq[:]=0;sat.dq[:]=0;sat.data[:]=100
        for obj,name in zip((m,mask,sat),('raw','mask','sat')):obj.save(str(self.root/(name+'.asdf')))
        out=self.root/'runs'
        self.invoke('saturation',self.root/'raw.asdf','--mask-ref',self.root/'mask.asdf','--sat-ref',self.root/'sat.asdf','--out',out,'--pixel',6,6,'--pixel',7,6,'--fixture','--grow',1,'--backup',0)
        r=json.loads((out/'audit.json').read_text())
        self.assertEqual(r['dq_init'],'COMPLETE')
        self.assertEqual(np.load(out/'grow_0/first.npy')[6,7],-1)
        # stcal versions differ: the partial group may be SAT or DNU.
        partial = np.load(out/'grow_0/groupdq.npy')[1,6,6]
        self.assertTrue(int(partial) & 3)
        expected = 1 if int(partial) & 2 else 2
        self.assertEqual(np.load(out/'grow_1/first.npy')[6,7],expected)
        self.assertEqual(np.load(out/'grow_0/valid_count.npy')[6,6],1)
        other=self.root/'backup'
        self.invoke('saturation',self.root/'raw.asdf','--mask-ref',self.root/'mask.asdf','--sat-ref',self.root/'sat.asdf','--out',other,'--pixel',6,6,'--fixture','--backup',1,'--pdf',self.root/'sat.pdf','--save-steps','dq_init','saturation')
        self.assertEqual(np.load(other/'grow_0/first.npy')[6,6],1)
        self.assertTrue((self.root/'sat.pdf').read_bytes().startswith(b'%PDF'))


if __name__=='__main__':unittest.main()