"""Offline engineering fixtures only. No detector calibration or scientific validation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        atlas = Mock()
        with patch('phot_series.timing_atlas', atlas):
            timing.main(self.args+['--csv',str(path),'--min-period','1','--max-period','5'])
        atlas.assert_called_once()
        curves, targets, opts, directory = atlas.call_args.args
        self.assertEqual(targets.rank_id.tolist(), ['S0001'])
        self.assertEqual(opts.method, 'crowdscope')
        self.assertEqual(directory, self.dest.resolve())
        self.assertIn('phase', curves)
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

    def official(self, method='official'):
        meta = dict(method=method, status='COMPLETE', ra=15., dec=0., match_arcsec=.07)
        (self.run_dir/'summary.json').write_text(json.dumps(meta))
        rows = [dict(file=f'p{k}.asdf', band='X', label=i, official_ra=15+(i+.04*k)/3600,
                     official_dec=0., start_time=f'2026-01-0{k+1}T00:00:00',
                     psf_flux=f, psf_flux_err=1, **dict.fromkeys(timing.FLAGS,0))
                for k in range(2) for i,f in enumerate([-2,20,30])]
        raw = pd.DataFrame(rows)
        for name in ['catalog.csv','photometry.csv']:
            raw.to_csv(self.run_dir/name,index=False)
        return raw, meta

    def test_old_official_and_comparisons(self):
        self.official()
        o = SimpleNamespace(run=self.run_dir, top=1, comparisons=['R0002','R0003'], csv=None)
        t, targets, cat = timing.cache(o)
        self.assertEqual((len(t),len(cat)), (6,3))
        self.assertEqual(targets.source_id.tolist(), ['R0001'])
        a = timing.curves(t, targets, cat, o)
        self.assertEqual(set(a.series), {'RomanCal','relative'})
        self.assertTrue(a.usable.all() and (a.flux_njy < 0).all())
        self.assertEqual(np.ptp(a.mjd), 1.)
        self.assertEqual(set(a.ensemble.dropna()), {'R0002,R0003'})
        timing.main(self.args[:2]+['--top','1']+self.args[-2:]+['--comparisons','R0002','R0003'])
        index = pd.read_csv(self.dest/'lightcurve_index.csv')
        self.assertEqual(index.usable_timed.tolist(), [2])
        self.assertEqual(index.rank_id.tolist(), ['R0001'])

    def test_crowd_replay_original_clock(self):
        from phot_report import fingerprint
        folder = self.root/'replay'/'figures'/'unified'
        folder.mkdir(parents=True)
        self.t[['file','band']].drop_duplicates().to_csv(self.run_dir/'inputs.csv',index=False)
        cat = timing.ranked(pd.read_csv(self.run_dir/'catalog.csv'))
        cat.assign(rank=cat.rank_id,rows=6).to_csv(folder/'Rank.csv',index=False)
        entries = timing.attach(self.t,cat)
        entries.assign(rank=entries.rank_id).to_csv(folder/'entries.csv',index=False)
        meta = dict(method='crowdscope',status='COMPLETE',science_hash=fingerprint(self.run_dir),replayed=str(self.run_dir))
        (self.root/'replay'/'summary.json').write_text(json.dumps(meta))
        o = SimpleNamespace(run=self.root/'replay',sources=['C000003','S0001'],comparisons=None,csv=None)
        t, targets, full = timing.cache(o)
        self.assertTrue(o.fingerprint_verified)
        self.assertEqual(targets.rank_id.tolist(),['S0003','S0001'])
        self.assertEqual(set(timing.curves(t,targets,full,o).time_origin),{'npz'})
        entries.assign(rank=entries.rank_id,flux_njy=0).to_csv(folder/'entries.csv',index=False)
        with self.assertRaisesRegex(ValueError,'disagree'):
            timing.cache(o)

    def test_l4_replay_and_integrity(self):
        raw, meta = self.official('l4')
        root = self.root/'replay'
        folder = root/'figures'/'unified'
        folder.mkdir(parents=True)
        (root/'summary.json').write_text(json.dumps(dict(meta,replayed=str(self.root/'absent'),science_hash='unavailable')))
        ranks = ['O0001','O0002','O0003']
        cat = pd.DataFrame(dict(rank=ranks,distance_arcsec=[.02,1.02,2.02],ambiguous=[False,True,False],rows=2))
        cat.iloc[::-1].to_csv(folder/'Rank.csv',index=False)
        entries = raw.rename(columns={'official_ra':'ra','official_dec':'dec'}).assign(rank=ranks*2)
        entries.loc[0,'warning_flags'] = 1
        entries.loc[2,'psf_flux_err'] = 0
        entries.to_csv(folder/'entries.csv',index=False)
        o = SimpleNamespace(run=root,sources=['O0003','O0001'],comparisons=None,csv=None)
        t, targets, full = timing.cache(o)
        self.assertEqual(targets.rank_id.tolist(),o.sources)
        self.assertEqual(t.usable.tolist(),[False,True,False,False,False,True])
        self.assertEqual(set(timing.curves(t, targets, full, o).series), {'Archive L4'})
        entries.drop(columns='image_flags').to_csv(folder/'entries.csv',index=False)
        self.assertFalse(timing.cache(o)[0].usable.any())
        entries.loc[0,'rank'] = 'O0003'
        entries.to_csv(folder/'entries.csv',index=False)
        with self.assertRaisesRegex(ValueError,'membership'):
            timing.cache(o)

    def test_coadd_boundaries(self):
        raw, meta = self.official('l4')
        (self.run_dir/'summary.json').write_text(json.dumps(dict(meta,level=3)))
        o = SimpleNamespace(run=self.run_dir,top=1)
        with self.assertRaisesRegex(ValueError,'nJy'):
            timing.cache(o)
        raw.assign(flux_unit='nJy').to_csv(self.run_dir/'photometry.csv',index=False)
        self.assertTrue(timing.cache(o)[0].usable.all())
        with self.assertRaisesRegex(ValueError,'coadds'):
            timing.main(self.args[:2]+['--top','1']+self.args[-2:])
        raw.drop(columns=['psf_flux','psf_flux_err']).to_csv(self.run_dir/'photometry.csv',index=False)
        with self.assertRaisesRegex(ValueError,'position-only'):
            timing.cache(o)
        self.assertFalse(self.dest.exists())

    def test_coadd_local_units(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        raw, meta = self.official('l4')
        folder = self.run_dir/'figures'/'unified'
        folder.mkdir(parents=True)
        (self.run_dir/'summary.json').write_text(json.dumps(dict(method='l4',level=3,status='COMPLETE')))
        parent = 'p_coadd.asdf'
        data = raw.iloc[:3].rename(columns={'official_ra':'ra','official_dec':'dec'}).assign(file=parent,catalog='p_cat.parquet')
        positions = data.drop(columns=['psf_flux','psf_flux_err','start_time'])
        for name in ('photometry.csv','catalog.csv'):
            positions.to_csv(self.run_dir/name,index=False)
        ranks = ['O0001','O0002','O0003']
        positions.assign(rank=ranks).to_csv(folder/'entries.csv',index=False)
        pd.DataFrame(dict(rank=ranks,distance_arcsec=[0.,1.,2.],ambiguous=False,rows=1)).to_csv(folder/'Rank.csv',index=False)
        path = self.root/'p_cat.parquet'
        table = pa.Table.from_pandas(data,preserve_index=False).replace_schema_metadata({b'roman.meta.image.filename':parent.encode()})
        pq.write_table(table,path)
        o = SimpleNamespace(run=self.run_dir,top=1,l4=self.root)
        with self.assertRaisesRegex(ValueError,'units'):
            timing.cache(o)
        for key in ['psf_flux','psf_flux_err']:
            field = table.schema.field(key).with_metadata({b'unit':b'nJy'})
            table = table.set_column(table.schema.get_field_index(key),field,table[key])
        pq.write_table(table,path)
        t, targets, _ = timing.cache(o)
        self.assertEqual(o.method,'l4_coadd')
        self.assertEqual(t.flux_njy.tolist(),[-2,20,30])
        self.assertEqual(targets.rank_id.tolist(),['O0001'])

    def test_reference_branch_and_top(self):
        (self.run_dir/'summary.json').write_text(json.dumps(dict(method='all',status='PARTIAL')))
        rows = self.t.assign(status='mutual', ambiguous=False, psf_flux=-1., psf_flux_err=1.,
                             **dict.fromkeys(timing.FLAGS,0))
        rows.loc[1,'ambiguous'] = True
        pd.concat([rows.assign(reference=k) for k in ['official','l4']]).to_csv(self.run_dir/'photometry.csv',index=False)
        o = SimpleNamespace(run=self.run_dir, top=1, comparisons=['C000001'], csv=None)
        with self.assertRaisesRegex(ValueError,'reference'):
            timing.cache(o)
        o.reference = 'official'
        a = timing.curves(*timing.cache(o),o)
        self.assertEqual(set(a.series), {'CrowdScope','reference'})
        self.assertEqual(a.groupby('series').usable.sum().to_dict(), {'CrowdScope':6,'reference':5})
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            timing.main(self.args+['--top','2'])
        o.top = 0
        with self.assertRaisesRegex(ValueError,'positive'):
            timing.cache(o)

    def test_official_ranked_pdfs_and_matched_l4(self):
        self.official()
        opt=SimpleNamespace(run=self.run_dir,top=2)
        t,targets,cat=timing.cache(opt)
        folder=self.run_dir/'figures'/'unified'
        folder.mkdir(parents=True)
        cols=['file','band','label','psf_flux','psf_flux_err']
        t[cols].to_csv(folder/'L4_entries.csv',index=False)
        pairs=t[['rank_id','file','band','label']].rename(columns={'rank_id':'rank','label':'l4_label'})
        pairs=pairs.assign(strict=t.flux_njy>10,status='matched',primary_njy=t.flux_njy,l4_njy=t.flux_njy)
        pairs.to_csv(folder/'pairs.csv',index=False)
        args=['--run',str(self.run_dir),'--top','2','--out']
        sed.main(args+[str(self.dest)])
        timing.main(args+[str(self.root/'LC')])
        self.assertEqual(pd.read_csv(self.dest/'l4_matched_sed.csv').source_id.tolist(),['R0002'])
        self.assertEqual(pd.read_csv(self.root/'LC/lightcurve_index.csv').l4_matched.tolist(),[0,2])
        for directory,name in [(self.dest,'SED_ranked'),(self.root/'LC','Lightcurve_ranked')]:
            self.assertTrue((directory/(name+'.pdf')).read_bytes().startswith(b'%PDF'))
            self.assertTrue((directory/(name+'.png')).is_file())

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
