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

    def test_partial_forced(self):
        from roman_dia import psf
        p=self.p
        b=p/'build'
        main(['build','30','20','--refs',str(p/'e0.fits'),'--epochs',str(p/'e2.fits'),
              '--method','cross','--ref-fwhm','2.35','--fwhm','2.35','--out',str(b)])
        k=psf(None,1.5)
        meta=json.loads((b/'run.json').read_text())
        original=meta['epochs'][0]
        meta['epochs']=[]
        rng=np.random.default_rng(173)
        for i,flux in enumerate([500,-400,0,300,200,100]):
            file=f'inj{i}.fits'
            with fits.open(b/original['product']) as hd:
                d=rng.normal(7,1,(129,129))
                d[61:68,61:68]+=flux*k
                d[24:31,24:31]+=200*k
                mask=np.zeros_like(d,dtype='u1')
                if i!=5:
                    mask[63:65,61:63]=1
                    mask[65:68,61:64]=1
                if i==3:mask[64,64]=1
                if i==4:mask[61:64,61:68]=1
                d[mask>0]=1e8 # finite sentinel must still be rejected
                hd[0].data=d
                hd['MASK'].data=mask
                hd['PSF'].data=k
                hd[0].header['MJD-OBS']=original['mjd']+i
                hd.writeto(b/file)
            meta['epochs'].append(dict(original,product=file,mjd=original['mjd']+i,path=file))
        (b/'run.json').write_text(json.dumps(meta))
        for mode,extra in [('strict',[]),('partial',['--partial-forced'])]:
            main(['detect','--run',str(b),'--out',str(p/mode),*extra])
        a=p/'strict'; q=p/'partial'
        self.assertEqual((a/'candidates.csv').read_bytes(),(q/'candidates.csv').read_bytes())
        self.assertGreater(len(pd.read_csv(q/'candidates.csv')),0)
        f=pd.read_csv(q/'forced.csv'); s=pd.read_csv(a/'forced.csv')
        print('Masked injections',f[['delta_njy','score','status','reason']].to_string(index=False))
        self.assertEqual(f.status.tolist(),['PARTIAL_MASK']*3+['HOLD','HOLD','OK'])
        self.assertEqual(s.status.tolist(),['HOLD']*5+['OK'])
        self.assertEqual(s.delta_njy.iloc[-1],f.delta_njy.iloc[-1])
        self.assertTrue(f.delta_njy.iloc[3:5].isna().all())
        self.assertEqual(f.reason.iloc[3],'MASKED_CORE')
        self.assertEqual(f.valid_pixels.iloc[0],36)
        self.assertGreater(f.psf_fraction.iloc[0],.96)
        np.testing.assert_allclose(f.delta_njy.iloc[:3],[500,-400,0],atol=10)
        self.assertLess(abs(f.score.iloc[2]),3)
        info=json.loads((q/'run.json').read_text())
        self.assertEqual((info['usable'],info['partial_mask'],info['held']),(1,3,2))

    def test_peak_ranking(self):
        from dia_atlas import rank,annotate
        from astropy.coordinates import SkyCoord
        def fixture_table(coords):
            return pd.DataFrame([dict(x=i,y=10,ra=30+i/36000,dec=20,delta_njy=i,score=i) for i in coords])
        ab=dict(table=fixture_table([2,7,12]),center=SkyCoord(30,20,unit='deg'),scale=.1,
                band='F158',threshold=5,half=2,ref=np.zeros(4),sci=np.zeros(4),files=['a','b'],times=[1,2])
        ba=dict(ab,table=fixture_table([3,7,20]),files=['b','a'],times=[2,1])
        t=rank(ab,ba)
        self.assertEqual(t.match.tolist(),['paired','paired','AB only','BA only'])
        self.assertEqual(t.id.tolist(),['D01','D02','D03','D04'])
        self.assertEqual(sorted(t.ab_row.dropna()),[1,2,3])
        self.assertEqual(sorted(t.ba_row.dropna()),[1,2,3])
        cat=self.p/'rank.csv'
        tab=fixture_table([2,7,7.1]);tab['rank']=['A','B','C'];tab.to_csv(cat,index=False)
        annotate(t,['L4='+str(cat)],.06)
        self.assertEqual(t.L4_state.tolist(),['NEARBY','MULTIPLE','NO_MATCH_IN_TABLE','NO_MATCH_IN_TABLE'])
        with self.assertRaises(ValueError):rank(ab,ab)
        self.assertEqual(len(rank(dict(ab,table=ab['table'].iloc[:0]),None)),0)

    @unittest.skipUnless(importlib.util.find_spec('sfft_rapid_crowded'),'Optional IPAC wrapper')
    def test_pair_atlas(self):
        q=self.p/'pair'; t=self.p/'replay'
        main(['search','30','20','--pair',str(self.p/'e0.fits'),str(self.p/'e2.fits'),
              '--fwhm','2.35482','--out',str(q)])
        args=['atlas','--run',str(q/'AB_detect'),'--reverse',str(q/'BA_detect')]
        for file in self.p.glob('e*.fits'):file.unlink()
        main(args+['--out',str(t)])
        self.assertEqual((q/'Rank.csv').read_bytes(),(t/'Rank.csv').read_bytes())
        r=pd.read_csv(t/'Rank.csv')
        self.assertTrue((r.match=='paired').any())
        self.assertTrue((t/'pages/page_02.png').exists())
        self.assertIn('page_02.png',(t/'index.html').read_text())
        self.assertTrue((t/'Atlas.pdf').read_bytes().startswith(b'%PDF'))
        with self.assertRaises(SystemExit):main(args+['--out',str(t)])
        with self.assertRaises(SystemExit):main(['atlas','--run',str(q/'AB_detect'),'--reverse',str(q/'AB_detect'),'--out',str(self.p/'wrong')])
        self.assertFalse((self.p/'wrong').exists())
        for name in ['AB_detect','BA_detect']:
            path=q/name/'candidates.csv'
            pd.read_csv(path).iloc[:0].to_csv(path,index=False)
            path=q/name/'run.json';m=json.loads(path.read_text());m['candidates']=0;path.write_text(json.dumps(m))
        main(args+['--out',str(self.p/'empty')])
        self.assertTrue(pd.read_csv(self.p/'empty/Rank.csv').empty)

    def test_filter(self):
        p=self.p
        fits.setval(p/'e1.fits','FILTER',value='F062')
        with self.assertRaisesRegex(ValueError,'Filter mismatch'):
            main(['build','30','20','--refs',str(p/'e0.fits'),'--epochs',str(p/'e1.fits'),
                  '--method','sfft','--fwhm','2.35','--out',str(p/'bad')])
        self.assertFalse((p/'bad').exists())
