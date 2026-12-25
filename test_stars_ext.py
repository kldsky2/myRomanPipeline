"""Offline engineering fixtures only. No detector calibration or scientific validation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import roman_sed as sed
import roman_timing as timing


class Stars(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root/'run'
        (self.run_dir/'crowdscope').mkdir(parents=True)
        ids = ['C000001','C000002','C000003']
        pd.DataFrame(dict(source_id=ids,distance_arcsec=[1,0,2])).to_csv(self.run_dir/'catalog.csv',index=False)
        rows = []
        for j, band in enumerate(['X','Y','Z']):
            for k in range(2):
                name = f'{band}{k}'
                np.savez(self.run_dir/'crowdscope'/f'{name}.npz',start_time=f'2026-01-0{k+1}T00:00:00')
                for sid, f in zip(ids,[20,[-1,4,6][j],30]):
                    rows.append(dict(source_id=sid,file=name+'.asdf',band=band,flag='OK',
                                     flux_njy=f*(k+1),err_njy=1.))
        self.t = pd.DataFrame(rows)
        self.t.to_csv(self.run_dir/'photometry.csv',index=False)
        self.dest = self.root/'results'
        self.args = ['--run',str(self.run_dir),'--sources','S0001','--out',str(self.dest)]

    def test_external_period_and_ensemble(self):
        x = np.sort(np.random.default_rng(42).uniform(0,30,90))
        path = self.root/'extra.csv'
        pd.DataFrame(dict(source_id='C000002',file=np.arange(len(x)),band='Y',mjd=60000+x,
                          flux_njy=5+np.sin(2*np.pi*x/2.1),err_njy=.1)).to_csv(path,index=False)
        timing.main(self.args+['--csv',str(path),'--min-period','1','--max-period','5'])
        a = pd.read_csv(self.dest/'curves.csv')
        self.assertEqual(set(a.source_id), {'C000002'})
        g = a[a.series=='relative']
        self.assertEqual(set(g.time_origin), {'npz'})
        self.assertEqual(len(g),6)
        np.testing.assert_allclose(g.residual_njy,0,atol=1e-10)
        s = pd.read_csv(self.dest/'constants.csv')
        self.assertAlmostEqual(s.loc[s.series=='external','period_d'].item(),2.1,delta=.03)
        self.assertTrue(a.loc[a.series=='external','phase'].between(0,1).all())
        self.assertTrue(pd.read_csv(self.dest/'periodograms.csv').window.between(0,1).all())

    def test_sparse_constant_and_mask(self):
        x = pd.DataFrame(dict(mjd=[0,1,1,2],flux_njy=[1,2,3,4],err_njy=1))
        result, scan = timing.search(x,.2,1)
        self.assertEqual(result['n_unique'],3)
        self.assertTrue(scan.power.isna().all())
        self.assertNotIn('period_d',result)
        self.t.loc[1,'err_njy'] = 0
        self.t.loc[4,'flag'] = 'BAD'
        self.t.to_csv(self.run_dir/'photometry.csv',index=False)
        sed.main(self.args+['--extinction','X=0.2','--extinction','Y=1','--extinction','Z=0'])
        s = pd.read_csv(self.dest/'sed.csv').set_index('band')
        self.assertEqual(s.loc['X','n'],0)
        self.assertAlmostEqual(s.loc['Y','ab']-s.loc['Y','ab0'],1)
        self.assertAlmostEqual(s.loc['Y','flux_njy'],6)
        self.assertAlmostEqual(s.loc['Y','err_njy'],1/np.sqrt(2))
        self.assertAlmostEqual(sed.ab(1e9,1)[0],8.90)

    @unittest.skipUnless(__import__('importlib.util',fromlist=['find_spec']).find_spec('dust_extinction'),'optional dust_extinction')
    def test_synphot_screen_and_signed_fit(self):
        opts = []
        for i, band in enumerate('XYZ'):
            path = self.root/(band+'.csv')
            pd.DataFrame(dict(wavelength_A=np.linspace(6000,8000,51)+3000*i,
                              throughput=np.r_[0,np.ones(49),0])).to_csv(path,index=False)
            opts += ['--passband',f'{band}={path}']
        w = np.linspace(5000,15000,501)
        for name, flux in [('flat',np.ones(len(w))*100),('red',w/100)]:
            path = self.root/(name+'.csv')
            pd.DataFrame(dict(wavelength_A=w,flux_njy=flux)).to_csv(path,index=False)
            opts += ['--spectrum',f'{name}={path}']
        sed.main(self.args+opts+['--temperatures','3500','6000','--ebv','0.2',
                                 '--distance-grid','0','0.2','--absolute-10pc','--pairs'])
        d=pd.read_csv(self.dest/'distance_grid.csv')
        self.assertEqual(len(d),10)
        self.assertEqual(set(d.ebv),{0.,.2})
        flat=d[(d.primary=='flat') & (d.ebv==0)]
        self.assertAlmostEqual(flat[flat.secondary=='flat'].distance_pc.item()/flat[flat.secondary.isna()].distance_pc.item(),np.sqrt(2))
        g = pd.read_csv(self.dest/'synthetic.csv')
        self.assertEqual(len(g),12)
        self.assertTrue((g.model_njy < g.intrinsic_njy).all())
        np.testing.assert_allclose(g[g.model=='flat'].intrinsic_njy,100,rtol=1e-4)
        s = pd.read_csv(self.dest/'sed.csv')
        self.assertTrue(s.A_mag.is_monotonic_decreasing)
        self.assertLess(s.flux_njy.iloc[0],0)
        self.assertTrue(np.isnan(s.ab.iloc[0]))
        f = pd.read_csv(self.dest/'fits.csv')
        self.assertEqual(len(f),4)
        self.assertTrue((f.n==3).all())
        m = g[g.model=='flat'].model_njy.to_numpy()
        self.assertAlmostEqual(f[f.model=='flat'].scale.item(),(m@s.flux_njy)/(m@m))
        self.assertTrue(sed.fit_grid(s.assign(flux_njy=-1),g).at_boundary.all())

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            sed.main(self.args+['--ebv','0.3'])
        with self.assertRaises(ValueError):
            sed.main(self.args[:-1]+[str(self.run_dir/'bad')])
        with self.assertRaises(ValueError):
            timing.main(self.args+['--sources','S0001','C000002'])
        pd.concat([self.t,self.t]).to_csv(self.run_dir/'photometry.csv',index=False)
        with self.assertRaises(ValueError):
            sed.main(self.args)
        self.assertFalse(self.dest.exists())


if __name__ == '__main__':
    unittest.main()
