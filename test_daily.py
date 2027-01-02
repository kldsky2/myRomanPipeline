"""No-network acceptance tests for the daily dispatcher and archive adapters."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json,sqlite3,subprocess,sys
from contextlib import closing
from astropy.io import fits
from astropy.table import Table
import roman_daily as d
import daily_sources as src

DAY=date(2026,10,7)
ROW=dict(fileSetName='r0105403003001001008_0002_wfi17_f062',dataset_category='detector',
         exposure_start_time='2026-10-07T20:11:25.0050000',exposure_time=35.5,
         program_category='COM', s_region='POLYGON ICRS 359.9 -0.1 0.1 -0.1 0.1 0.1 359.9 0.1')
SECOND=dict(ROW,fileSetName=ROW['fileSetName'].replace('17','18'))


class Daily(TestCase):
    def test_window(self):
        self.assertEqual(d.dates(days=2,today=DAY),[date(2026,10,5),date(2026,10,6)])
        self.assertEqual(len(d.dates(future=True,today=DAY)),7)
        with self.assertRaises(ValueError):d.dates(days=0)
        self.assertEqual(d.select([dict(ROW,exposure_start_time='2026-10-08T00:00:00Z')],DAY)[0],[])
        self.assertEqual(len(d.select([dict(ROW,exposure_start_time='2026-10-08T01:00:00+08:00')],DAY)[0]),1)

    def test_dedupe(self):
        rows,errors=d.select([ROW,SECOND,ROW,dict(ROW,dataset_category='skycell')],DAY)
        self.assertEqual(errors,{})
        self.assertEqual(len(rows),2)
        self.assertEqual([r['seconds'] for r in d.aggregate(rows)],[35.5])
        self.assertEqual(len(d.select([ROW],DAY,['F158'])[0]),0)
        with self.assertRaises(ValueError):d.select([ROW,dict(ROW,exposure_time=99)],DAY)
        self.assertEqual(d.select([dict(ROW,exposure_start_time=None)],DAY)[1],{'missing start':1})

    def test_pagination(self):
        def body(rows,n=3):return dict(search_params=dict(offset=0,sort_by=['fileSetName']),results=rows,totalResults=n)
        third=dict(ROW,fileSetName=ROW['fileSetName'].replace('17','19'))
        second=body([SECOND,third]);second['search_params']['offset']=1
        with patch.object(src.coord,'get',side_effect=[body([ROW,SECOND]),second]) as mock:
            self.assertEqual(len(src.pages(None,DAY,'WFI')),3)
            q=mock.call_args.kwargs['json'];self.assertNotIn('target',q);self.assertFalse(q['skip_count'])
            self.assertEqual(q['conditions'][0]['exposure_start_time'],'2026-10-07..2026-10-08')
        second['results']=[ROW,third]
        with patch.object(src.coord,'get',side_effect=[body([ROW,SECOND]),second]),self.assertRaises(ValueError):src.pages(None,DAY,'WFI')
        with patch.object(src.coord,'get',side_effect=ConnectionError),self.assertRaises(RuntimeError):src.query(DAY)

    def test_nexus_sort_echo(self):
        for echo in ('fileSetName',['filesetname'],['fileSetName','ArchiveFileID'],None,[]):
            def packet(offset,rows):
                return dict(search_params=dict(offset=offset,sort_by=echo),results=rows,totalResults=2)
            with self.subTest(echo=echo),patch.object(src.coord,'get',return_value=packet(0,[SECOND,ROW])):
                self.assertEqual(len(src.pages(None,DAY,'WFI')),2)
            with patch.object(src.coord,'get',side_effect=[packet(0,[ROW]),packet(1,[SECOND])]):
                self.assertEqual(len(src.pages(None,DAY,'WFI')),2)
            with patch.object(src.coord,'get',side_effect=[packet(0,[SECOND]),packet(1,[ROW])]),self.assertRaisesRegex(ValueError,'order'):
                src.pages(None,DAY,'WFI')

    def test_single_row_pages_and_midnight(self):
        midnight=dict(SECOND,exposure_start_time='2026-10-08T00:00:00Z')
        pages=[dict(search_params=dict(offset=i,sort_by=['fileSetName']),results=[r],totalResults=2)
               for i,r in enumerate([ROW,midnight])]
        with patch.object(src.coord,'get',side_effect=pages) as get:
            self.assertEqual(src.pages(None,DAY,'WFI'),[ROW])
            self.assertEqual(get.call_args.kwargs['json']['offset'],1)

    def test_safe_diagnostics(self):
        bad=dict(search_params={'offset':0,'sort_by':['fileSetName']},results=[ROW],totalResults=1,
                 messages=['invalid field filedate https://secret.invalid/?token=SECRET'])
        with patch.object(src.coord,'get',return_value=bad),self.assertRaises(RuntimeError) as err:
            src.query(DAY,'wfi')
        msg=str(err.exception)
        self.assertIn('messages',msg);self.assertIn('page=1',msg);self.assertNotIn('SECRET',msg)
        broken=dict(bad,messages=[],results=[dict(ROW,exposure_start_time='secret-string')])
        with patch.object(src.coord,'get',return_value=broken),self.assertRaises(RuntimeError) as err:
            src.query(DAY,'wfi')
        self.assertIn('exposure_start_time',str(err.exception));self.assertNotIn('secret-string',str(err.exception))

    def test_minimal_retry(self):
        first=dict(search_params={'offset':0,'sort_by':['fileSetName']},results=[],totalResults=0,messages=['invalid column filedate'])
        second=dict(first,results=[ROW],totalResults=1,messages=[])
        with patch.object(src.coord,'get',side_effect=[first,second]) as get:
            rows,origin,issues=src.query(DAY,'wfi')
        self.assertEqual((len(rows),origin),(1,'WFI'))
        self.assertIn('WFI_full',issues)
        q=get.call_args.kwargs['json'];self.assertNotIn('filedate',q['select_cols'])
        self.assertEqual(q['conditions'][0]['exposure_start_time'],'2026-10-07T00:00:00..2026-10-08T00:00:00')

    def test_fallback(self):
        ca=dict(obs_id=ROW['fileSetName'],obsid=123,t_min=(DAY-src.EPOCH).days+0.5,t_exptime=18)
        packet=dict(status='COMPLETE',data=[ca],paging=dict(rows=1,page=1,pagesFiltered=1,rowsFiltered=1,pageSize=1000))
        with patch.object(src.coord,'get',side_effect=[ConnectionError(),packet]):
            rows,method,errors=src.query(DAY)
        self.assertEqual(method,'CAOM');self.assertIn('WFI',errors)
        self.assertEqual(d.normalize(rows[0])['seconds'],18)

    def test_report_history(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp);catalog=p/'cat.csv';catalog.write_text('name,ra,dec\nHit,0,0\nMiss,180,0\n')
            args=[str(DAY),'--out',tmp,'--catalog',str(catalog)]
            with patch.object(d,'query',return_value=([ROW,SECOND],'WFI',{})):
                d.main(args);d.main(args)
            folder=p/str(DAY);info=json.loads((folder/'run.json').read_text())
            self.assertEqual((info['exposures'],info['matches'],info['changes']),(1,2,{}))
            self.assertEqual(info['known_seconds'],35.5);self.assertEqual(info['repeat_deg2'],0)
            self.assertEqual(len(Table.read(folder/'Footprints.ecsv')),2)
            with fits.open(folder/'Coverage.fits',checksum=True) as hd:self.assertEqual(max(hd[1].data['NEXP']),1)
            self.assertTrue((p/'Explorer.html').is_file())
            with patch.object(src.coord,'products') as listing:
                def mock_products(s,m):
                    self.assertEqual(len(m['parents']),2)
                    for k in m['parents']:
                        name=k+'_cal.asdf'
                        m['files'].append(dict(name=name,level='2',kind='cal',size=42,uri=src.coord.PREFIX+name,parents=[k],access='PUBLIC'))
                listing.side_effect=mock_products
                d.main(['--read',str(folder),'--plan','--exposure','1','--save',str(p/'selected.json')])
                self.assertTrue((p/'selected.json').is_file())
                d.main(['--read',str(folder),'--exposure','1','--save',str(p/'short.json')])
                self.assertTrue((p/'short.json').is_file())
                with self.assertRaises(SystemExit):
                    d.main(['--read',str(folder),'--save',str(p/'missing.json')])
                self.assertFalse((p/'missing.json').exists())
            with patch.object(d,'query',side_effect=AssertionError):
                d.main(['--read',str(folder),'--verbose','--exposure','1'])
                self.assertTrue((folder/'Explorer.html').is_file())
                with self.assertRaises(ValueError):d.main(['--read',str(folder),'--exposure','0'])
            db=p/'ObservationHistory'
            with closing(sqlite3.connect(db/'Roman_Observations.sqlite')) as c:
                self.assertEqual(c.execute('SELECT count(*) FROM observations').fetchone()[0],2)
            self.assertIn('Hit', (db/'TargetHistory.csv').read_text());self.assertNotIn('Miss',(db/'TargetHistory.csv').read_text())
            with patch.object(d,'query',side_effect=RuntimeError),self.assertRaises(RuntimeError): d.main(args)
            self.assertEqual(json.loads((folder/'run.json').read_text()),info)

    def test_schedule(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp);f=p/'example.csv';f.write_text('pid,start,filter,target\n1,2026-10-07T01:00:00,F062,Example\n')
            subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('roman.py')),'archive',str(DAY),'--schedule',str(f),'--out',tmp],check=True)
            self.assertFalse((p/'ObservationHistory').exists());self.assertIn('Example',next(p.rglob('Planned.csv')).read_text())
            with self.assertRaises(ValueError):src.parse_plan('<html>No schedule</html>')
