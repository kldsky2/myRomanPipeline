"""Local summary regression tests, synthetic Roman data only."""
from pathlib import Path
import csv,unittest,tempfile,json,subprocess,sys
from astropy.time import Time
from roman_datamodels.datamodels import ImageModel
from roman_summary import scan


def fixture(root):
    root.mkdir(parents=True,exist_ok=True)
    steps=('assign_wcs dark dark_decay dq_init flat_field flux linearity outlier_detection photom source_catalog ramp_fit refpix saturation skymatch tweakreg wfi18_transient')
    for i,det,band in [(1,1,'F158'),(1,2,'F158'),(2,1,'F158'),(3,1,'F062')]:
        path=root/f'r0105404007001001013_{i:04}_wfi{det:02}_{band.lower()}_cal.asdf'
        with ImageModel.create_fake_data(shape=(16,16)) as m:
            m.meta.product_type='l2' if det==1 else 'L2';m.meta.instrument.optical_element=band
            m.meta.instrument.detector=f'WFI{det:02}'
            m.meta.exposure.type='WFI_IMAGE'
            m.meta.exposure.effective_exposure_time=60.087
            m.meta.exposure.start_time=Time(f'2026-10-12T06:0{i}:00',scale='utc')
            m.meta.cal_step=dict.fromkeys(steps.split(),'INCOMPLETE')
            m.save(path)


class LocalSummary(unittest.TestCase):
    def test_local(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'data';fixture(root/'L2')
            (root/'L4').mkdir();(root/'L4/test.parquet').touch()
            (root/'L2/test.asdf.lock').touch();(root/'L2/test.asdf.state.json').touch()
            cmd=[sys.executable,'-B',str(Path(__file__).resolve().with_name('roman.py')),'summary','--out','overview']
            proc=subprocess.run(cmd,cwd=folder,text=True,capture_output=True)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            info=json.loads((root.parent/'overview/summary.json').read_text())
            self.assertEqual((info['files'],info['exposures']),(5,3))
            self.assertEqual(info['excluded_files'],2)
            self.assertNotIn('absolute_path',proc.stdout)
            self.assertEqual(info['levels'],{'L2':4,'L4':1})
            self.assertIn('120.174',proc.stdout)
            self.assertIn('F158 3/0/0',proc.stdout)
            self.assertEqual(info['bands'][1]['total_s'],120.174)
            self.assertAlmostEqual(info['bands'][1]['span_s'],60)
            self.assertNotEqual(subprocess.run(cmd,cwd=folder,capture_output=True).returncode,0)
            (root/'broken_cal.asdf').touch()
            rows,timeline,bands=scan(root,None)
            self.assertEqual(sum(r['status']=='SKIPPED' for r in rows),1)
            self.assertEqual(len(timeline),3)
            (root/'r0105404007001001013_0004_wfi01_f158_cal.asdf').write_bytes(b'not ASDF')
            proc=subprocess.run(cmd[:-1]+['partial'],cwd=folder,text=True,capture_output=True)
            self.assertEqual(proc.returncode,1)
            result=json.loads((root.parent/'partial/summary.json').read_text())
            self.assertEqual(result['file_status']['ERROR'],1)
            self.assertEqual(result['exposures'],3)
            self.assertEqual(result['status'],'PARTIAL')

    def test_verbose_kinds(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve()/'data'
            deep=root/('long path '+'x'*100)
            fixture(deep)
            cal=set(deep.iterdir())
            other={root/'tile_f158_COADD.ASDF',root/'L4/tile_f158_Cat.parquet'}
            (root/'L4').mkdir()
            for path in other:path.write_bytes(b'abc')
            for name in ('a_uncal.asdf','a_calibration.asdf','a_cat.parquet.part','a_cal.txt','a_cal_extra.fits.gz'):
                (root/name).touch()
            for kinds,expected,n in [(['CAL'],cal,3),(['cal','CoAdd','CAT'],cal|other,3),
                                     (['cat','coadd'],other,0),(['ca'],set(),0)]:
                with self.subTest(kinds=kinds):
                    if not n:(root/'broken_cal.asdf').touch()
                    out=root.parent/'-'.join(kinds)
                    cmd=[sys.executable,'-B',str(Path(__file__).resolve().with_name('roman.py')),
                         'summary','--verbose','--out',str(out),'--kind',*kinds]
                    proc=subprocess.run(cmd,cwd=folder,text=True,capture_output=True)
                    self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
                    info=json.loads((out/'summary.json').read_text())
                    self.assertEqual((info['files'],info['exposures']),(len(expected),n))
                    self.assertEqual(info['bytes'],sum(p.stat().st_size for p in expected))
                    self.assertEqual(info['total_effective_s'],180.261 if n else 0)
                    self.assertEqual(sum(info['file_status'].values()),len(expected))
                    self.assertIn(f'{len(expected)} data files',(out/'index.html').read_text())
                    for path in expected:self.assertEqual(proc.stdout.count(str(path)),1)
                    self.assertNotIn('uncal.asdf',proc.stdout)
                    self.assertNotIn('broken_cal.asdf',proc.stdout)
                    if not expected:self.assertIn('No matching products',proc.stdout)
                    with (out/'files.csv').open() as f:
                        self.assertEqual({root/r['path'] for r in csv.DictReader(f)},expected)
                    with (out/'exposures.csv').open() as f:
                        self.assertEqual(len(list(csv.DictReader(f))),n)
                    with (out/'filters.csv').open() as f:
                        self.assertEqual(sum(int(r['files']) for r in csv.DictReader(f)),4 if n else 0)

    def test_filter_intersection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'data';fixture(root)
            (root/'test_f158_cat.parquet').touch()
            (root/'test_f062_cat.parquet').touch()
            rows, timeline, _=scan(root,None,['CAL'],['f158'])
            self.assertEqual((len(rows),len(timeline)),(3,2))
            self.assertTrue(all(r['product_filter']=='F158' and Path(r['absolute_path']).is_file() for r in rows))
            self.assertEqual(len(scan(root,None,['cat'],['F062','F158'])[0]),2)
            self.assertEqual(scan(root,None,None,['F213']),([],[],[]))

    def test_empty(self):
        with tempfile.TemporaryDirectory() as f:
            self.assertEqual(scan(Path(f),None),([],[],[]))
