"""Cross-stage local engineering regression tests. No archives or external data."""
import importlib.util
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import sys
import numpy as np
from astropy.table import Table
from astropy.io import fits
import roman_archive as arc
import roman_planning as planning
import roman_spectra as spectra


class Integration(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)

    def test_batch(self):
        path=self.root/'t.csv';path.write_text('id,ra,dec\na,20,0\nb,25,1\n')
        out=self.root/'batch'
        with patch.object(arc.coord,'search',return_value=dict(schema=1,parents={},files=[],gaps=[])) as call:
            self.assertEqual(arc.main(['--batch',str(path),'--out',str(out)]),0)
            self.assertEqual(call.call_count,2);self.assertEqual(len(list(out.glob('*.json'))),2)

    def test_grid(self):
        t=self.root/'in.csv';t.write_text('filter,magnitude,sn\nF106,23,50\nF106,25,20\n')
        out=self.root/'out';planning.grid(type('Grid',(),dict(mag=24,grid=t,out=self.root)))
        self.assertEqual(Table.read(self.root/'estimate.csv')['sn'][0],35.)
        with self.assertRaises(ValueError):planning.grid(type('Grid',(),dict(mag=26,grid=t,out=out)))

    def test_badmask_and_half(self):
        from roman_cutout import cutout
        import roman_cutout
        from astropy.wcs import WCS
        from contextlib import contextmanager
        w=WCS(naxis=2);w.wcs.crval=[10,20];w.wcs.crpix=[4,4];w.wcs.cdelt=[-.001,.001];w.wcs.ctype=['RA---TAN','DEC--TAN']
        @contextmanager
        def fixture(path):
            yield w,{'SCI':(np.ones((7,7),dtype='f2'),'DN/s'),'DQ2':(np.eye(7,dtype='uint32'),'')}
        with patch.object(roman_cutout,'image',fixture):result=cutout('local.asdf',10,20,5)
        self.assertEqual(result['BADMASK'].data.sum(),5);self.assertEqual(result['SCI'].data.dtype.itemsize,4)

    @unittest.skipUnless(importlib.util.find_spec('specreduce'),'optional Specreduce')
    def test_trace(self):
        im=fits.ImageHDU(np.ones((15,20)),name='SCI');im.header['BUNIT']='Jy'
        path=self.root/'test.fits';trace=self.root/'trace.csv';out=self.root/'result'
        fits.HDUList([fits.PrimaryHDU(),im,fits.ImageHDU(np.ones((15,20)),name='ERR')]).writeto(path)
        Table(dict(y=np.full(20,7),wavelength_um=np.linspace(1,2,20))).write(trace,format='ascii.csv')
        with patch.object(sys,'argv',['spectra',str(path),str(trace),'--out',str(out)]):spectra.main()
        t=Table.read(out/'spectrum.ecsv');np.testing.assert_allclose(t['box'],5.);np.testing.assert_allclose(t['box_err'],np.sqrt(5))

    @unittest.skipUnless(importlib.util.find_spec('roman_datamodels'),'optional RDM')
    def test_training(self):
        from phot_crowd import _psf
        rng=np.random.default_rng(192);y,x=np.mgrid[-5:6,-5:6];data=rng.normal(0,1,(201,201))
        for j in range(12,190,15):
            for i in range(12,190,15):
                dx,dy=rng.uniform(-.4,.4,2)
                data[j-5:j+6,i-5:i+6]+=rng.uniform(400,1200)*np.exp(-((x-dx)**2+(y-dy)**2)/1.6)
        args=(data,np.ones_like(data),np.isfinite(data),[100,100]);refs={}
        full=_psf(*args,exclude=10);trial=_psf(*args,exclude=10,audit=refs,bright_check=True)
        np.testing.assert_array_equal(full[0],trial[0]);self.assertIn('templates',refs)
        self.assertTrue(np.isfinite(refs['general'][refs['held']]).all())


if __name__=='__main__':unittest.main()
