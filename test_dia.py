"""Offline injection checks, not observed light curves."""
import json
from pathlib import Path
import tempfile
import unittest
import importlib.util
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from roman_dia import main


def fixture(root):
    rng = np.random.default_rng(205)
    y,x = np.indices((145,145))
    rows=[]
    for i,delta in enumerate([0,0,500,-400]):
        w = WCS(naxis=2)
        w.wcs.ctype=['RA---TAN','DEC--TAN']
        w.wcs.crval=[30,20]
        w.wcs.crpix=[73+i,73-i]
        w.wcs.cdelt=[-.11/3600,.11/3600]
        h=w.to_header()
        h.update(FILTER='F158',BUNIT='MJy/sr',**{'MJD-OBS':60000.+i})
        img=rng.normal(0,1,x.shape)+10+i
        for a in range(-45,46,15):
            for b in range(-45,46,15):
                flux=1000+delta if a==b==0 else 1200
                k=np.exp(-.5*((x-72-i-a)**2+(y-72+i-b)**2))
                img+=flux*k/k.sum()
        conv=1e15*np.deg2rad(.11/3600)**2
        path=root/f'e{i}.fits'
        fits.HDUList([fits.PrimaryHDU(img/conv,h),fits.ImageHDU(np.ones_like(img)/conv,name='ERR')]).writeto(path)
        rows.append(dict(file=path.name,band='F158',ra=30.,dec=20.,source_id='C01',
                         flux_njy=1000+delta,err_njy=3.,flag='OK'))
    pd.DataFrame(rows).to_csv(root/'crowd.csv',index=False)


class Injection(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)
        fixture(self.p)

    def evaluate(self,method):
        p=self.p
        args=['build','30','20','--refs',str(p/'e0.fits'),str(p/'e1.fits'),'--epochs',str(p/'e2.fits'),str(p/'e3.fits'),
              '--fwhm','2.35482','--method',method,'--out',str(p/'build')]
        if method!='sfft':args+=['--ref-fwhm','2.35482']
        main(args)
        main(['detect','--run',str(p/'build'),'--out',str(p/'result'),'--crowd',str(p/'crowd.csv')])
        f=pd.read_csv(p/'result/forced.csv')
        print(method, f.delta_njy.tolist())
        np.testing.assert_allclose(f.delta_njy,[500,-400],atol=30)
        np.testing.assert_allclose(f.crowd_delta_njy,[500,-400])
        c=pd.read_csv(p/'result/candidates.csv')
        self.assertEqual(set(c[(c.x==64)&(c.y==64)].sign),{'+','-'})
        self.assertTrue((p/'result/images.pdf').read_bytes().startswith(b'%PDF'))

    def test_cross(self):self.evaluate('cross')
    def test_zogy(self):self.evaluate('zogy')

    @unittest.skipUnless(importlib.util.find_spec('sfft_rapid_crowded'),'Optional IPAC wrapper')
    def test_sfft(self):self.evaluate('sfft')

    def test_overlap(self):
        file=str(self.p/'e0.fits')
        with self.assertRaisesRegex(ValueError,'distinct'):
            main(['build','30','20','--refs',file,'--epochs',file,'--method','sfft','--fwhm','2','--out',str(self.p/'bad')])
        self.assertFalse((self.p/'bad').exists())

    def test_hold_and_missing_crowd(self):
        p=self.p
        with fits.open(p/'e2.fits',mode='update') as hd:
            dq=np.zeros_like(hd[0].data,dtype='i2')
            dq[70,74]=1
            hd.append(fits.ImageHDU(dq,name='DQ'))
        main(['build','30','20','--refs',str(p/'e0.fits'),'--epochs',str(p/'e2.fits'),
              '--method','cross','--ref-fwhm','2.35','--fwhm','2.35','--out',str(p/'b')])
        main(['detect','--run',str(p/'b'),'--out',str(p/'d'),'--crowd',str(p/'absent.csv')])
        info=json.loads((p/'d/run.json').read_text())
        self.assertTrue(info['crowd'].startswith('FAILED'))
        self.assertEqual(info['usable'],0)
        row=pd.read_csv(p/'d/forced.csv').iloc[0]
        self.assertEqual(row.status,'HOLD')
        self.assertTrue(np.isnan(row.delta_njy))

    def test_filter(self):
        p=self.p
        fits.setval(p/'e1.fits','FILTER',value='F062')
        with self.assertRaisesRegex(ValueError,'Filter mismatch'):
            main(['build','30','20','--refs',str(p/'e0.fits'),'--epochs',str(p/'e1.fits'),
                  '--method','sfft','--fwhm','2.35','--out',str(p/'bad')])
        self.assertFalse((p/'bad').exists())
