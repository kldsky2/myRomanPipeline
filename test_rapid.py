"""Small offline format fixtures, never observations."""
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from roman_rapid import FILES, photometry


class Rally(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.out = self.root/'output'

    def cli(self, mode, *args, ok=True):
        cmd = [sys.executable, '-B', str(Path(__file__).resolve().with_name('roman.py')),
               'rapid', mode, '0', '0', '--out', self.out, *args]
        result = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        if ok:
            return json.loads((self.out/'run.json').read_text())
        return result.stderr

    def test_index(self):
        f = self.root/'index.csv'
        f.write_text('ra,dec,filter,mjdobs,difference_dir,packet_dir,packet_file\n'
                     '0,0,F158,8,x,y,z\n0,0,F062,2,a,b,c\n359.99,0,F062,5,d,e,f\n')
        args = ['--index',f,'--band','F062']
        self.assertIn('No matching', self.cli('plan',*args,'--rank','3',ok=False))
        result = self.cli('plan', *args)
        self.assertEqual(result['selected']['row0'], 2)
        self.assertEqual(result['packet'], 'e/packets/f')
        self.assertIn('already exists', self.cli('plan', *args, ok=False))

    def test_images(self):
        (self.root/'diff').mkdir()
        for i,name in enumerate(FILES[:3]):
            fits.writeto(self.root/name, np.arange(100).reshape(10,10)-i*25)
        pd.DataFrame(dict(x=[4,7],y=[3,8],isdiffpos=[True,False])).to_parquet(self.root/FILES[-1])
        result = self.cli('images','--local',self.root)
        self.assertEqual((result['positive'],result['negative']),(1,1))
        self.assertTrue((self.out/'images.pdf').read_bytes().startswith(b'%PDF'))

    def test_negative(self):
        d = dict(band='F062', midpointMjd=1., psfFlux=-3., psfFluxErr=1.)
        row = photometry(dict(diaSource=d))[0]
        self.assertIsNone(row['magAB'])
        self.assertEqual(row['psfFlux'],-3.)

    def test_reader(self):
        try:
            import fastavro
            import rapid_alert_packet
        except ImportError:
            self.skipTest('Optional RAPID reader not installed')
        def field(name, typ):
            return dict(name=name,type=typ)
        src = dict(type='record', name='Source', fields=[field(k,'double') for k in
                   ('ra','dec','midpointMjd','psfFlux','psfFluxErr')]+[field('band','string'),field('diaSourceId','long')])
        keys = ['cutout'+k for k in ('Science','Reference','Difference')]
        schema = dict(type='record',name='Fixture',fields=[field('diaSource',src),
                      field('prvDiaForcedSources',dict(type='array',items='Source'))]+[field(k,'bytes') for k in keys])
        buf = io.BytesIO()
        fits.writeto(buf,np.eye(9))
        d = dict(ra=.0001,dec=0.,midpointMjd=2.,psfFlux=10.,psfFluxErr=1.,band='F062',diaSourceId=77)
        row = dict(diaSource=d,prvDiaForcedSources=[dict(d,midpointMjd=1.,psfFlux=-1.)],**dict.fromkeys(keys,buf.getvalue()))
        path = self.root/'one.avro'
        with path.open('wb') as fp:
            fastavro.writer(fp,schema,[row])
        self.assertIn('No alert',self.cli('alert','--local',path,'--radius','.1',ok=False))
        self.assertFalse(self.out.exists())
        result = self.cli('alert','--local',path)
        self.assertAlmostEqual(result['separation_arcsec'],.36)
        self.assertTrue(result['cutouts'])
        df = pd.read_csv(self.out/'lightcurve.csv')
        self.assertEqual(df.kind.tolist(),['forced','current'])
        self.assertEqual(df.psfFlux.tolist(),[-1,10])
        self.assertTrue((self.out/'images.png').is_file())
