"""Offline engineering checks only. No archive access or observation inputs.

Examples:
  python test_rwfi_offline.py -v
  python test_rwfi_offline.py Offline.test_context"""
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent
L2 = ROOT / 'roman_l2.py'
PREVIEW = ROOT / 'wfi_mosaic.py'
MOSAIC = ROOT / 'wfi_stage1.py'


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Offline(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.cwd = Path(work.name)

    def cli(self, script, status, *args):
        result = subprocess.run([sys.executable, '-B', script, *args], cwd=self.cwd,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout + result.stderr

    def test_help(self):
        for path in (PREVIEW, L2):
            self.assertIn('--local', self.cli(path, 0, '--help'))

    def test_directory_entry(self):
        self.assertIn('Roman WFI',self.cli(ROOT,0))
        self.assertIn('--official',self.cli(ROOT,0,'phot','--help'))

    def test_phot_stream(self):
        from unittest.mock import patch, MagicMock
        import phot_official as official
        name='r0000000000000000000_0001_wfi01_f158_cal.asdf'
        for ext,data in [('cal.asdf', b'#ASDF 1.0.0'), ('cat.parquet',b'PAR1fixturePAR1')]:
            product=name.replace('cal.asdf',ext)
            session=MagicMock()
            response=session.__enter__.return_value.get.return_value.__enter__.return_value
            response.status_code=200
            response.json.return_value={'url':'https://test.s3.amazonaws.com/'+product+'?secret=private'}
            response.iter_content.return_value=[data[:3],data[3:]]
            with patch.object(official.coord,'public_session',return_value=session):
                response.headers={'Content-Length':str(len(data)+1)}
                with self.assertRaisesRegex(OSError,'length check'):
                    official.fetch(product,self.cwd)
                self.assertFalse((self.cwd/product).exists())
                response.headers={'Content-Length':str(len(data))}
                self.assertEqual(official.fetch(product,self.cwd).read_bytes(),data)

    def test_archive_inventory(self):
        import roman_archive as archive
        import roman_coord as coord
        files=[]
        for level,kind in [('2','cal'),('4','cat'),('4','segm')]:
            name='rtest_'+kind+'.asdf'
            files.append(dict(name=name,uri=coord.PREFIX+name,size=17,kind=kind,
                              level=level,parents=['p'],access='PUBLIC'))
        path=self.cwd/'archive.json'
        archive.save(archive.freeze(dict(schema=1,parents={'p':{'band':'F158'}},files=files)),path)
        self.assertTrue(path.with_suffix('.csv').exists() and (self.cwd/'archive_summary.csv').exists())
        args=('archive','--manifest',str(path))
        log=self.cli(ROOT/'roman.py',0,*args,'--level','2','4','--kind','cal','cat','--filters','F158','--plan')
        self.assertIn('Selected 2/3',log)
        self.assertNotIn('rtest_cal',log)
        self.assertIn('rtest_cal',self.cli(ROOT/'roman.py',0,*args,'--verbose'))
        legacy=self.cli(ROOT/'roman.py',0,*args,'--ids','1','--legacy')
        self.assertEqual(legacy, '#1 L2/F158/rtest_cal.asdf cal 17 B new 0 B\n'
                         'Selected 1/3 | known size 17 B | unknown 0 | cached 0 | verified 0 B | known remaining 17 B | errors 0\n')
        self.assertNotIn('rtest_segm',log)
        self.assertIn('Selected 1/3',self.cli(ROOT/'roman.py',0,*args,'--ids','2'))
        self.assertFalse((self.cwd/'data').exists())

    def test_archive_query_output(self):
        import roman_archive as archive
        self.assertEqual([archive.amount(1000**i) for i in range(5)],
                         ['1 B', '1.00 KB', '1.00 MB', '1.00 GB', '1.00 TB'])
        def search(pos):
            sources = {'CAOM': {'ok': True}, 'WFI': {'ok': False, 'error': 'timeout'}}
            for key, row in sources.items():
                print(key, row)
            return dict(schema=1, parents={}, files=[], gaps=['timeout'], sources=sources)
        out, err = io.StringIO(), io.StringIO()
        with patch.object(archive.coord, 'search', search), patch('sys.stdout', out), patch('sys.stderr', err):
            self.assertEqual(archive.main(['10', '20']), 1)
        self.assertNotIn('CAOM', out.getvalue())
        self.assertIn('timeout', out.getvalue())
        self.assertIn('archive gaps', err.getvalue())

    def test_archive_progress(self):
        import roman_archive as archive
        import os
        name = 'r' * 180 + '.asdf'
        for tty in (True, False):
            out = io.StringIO()
            out.isatty = lambda: tty
            with patch('sys.stdout', out), patch.object(archive, 'time') as clock, \
                    patch.object(archive.shutil, 'get_terminal_size', return_value=os.terminal_size((32, 20))):
                clock.monotonic.side_effect = [0, 0, .01, 1, 4, 11]
                progress = archive.Progress(2, 3, dict(name=name, size=10000), 10000, 20000)
                for n in (4000, 4100, 5000, 5300, 6000):
                    progress.update(n)
                progress.clear()
            text = out.getvalue()
            self.assertIn('[2/3] ' + name, text)
            self.assertIn('100 B/s', text)
            if tty:
                self.assertIn('F:60% T:80%', text)
                self.assertNotIn('F:41%', text)
                self.assertTrue(all(len(line) < 32 for line in text.split('\r')[1:]))
                self.assertRegex(text, r'\r +\r$')
            else:
                self.assertNotIn('\r', text)
                self.assertEqual(len(text.splitlines()), 2)
                self.assertIn('Total 16.00 KB/20.00 KB', text)

    def test_archive_stream_resume(self):
        import roman_archive as archive
        files = [dict(name=name, uri=archive.coord.PREFIX+name, size=10, level='2', kind='cal',
                      parents=['p'], access='PUBLIC') for name in ('a.asdf', 'b.asdf')]
        path = self.cwd/'inventory.json'
        archive.save(archive.freeze(dict(schema=1, parents={'p': {'band':'F158'}}, files=files)), path)
        # macOS temporary directories may have a symlinked ancestor.
        args = ['--manifest', str(path), '--out', str(self.cwd.resolve()), '--download']
        session = MagicMock()
        response = session.get.return_value.__enter__.return_value
        response.status_code = 206
        def run(offset, blocks, options, tty=False):
            response.headers = {'ETag':'"v1"', 'Content-Range':f'bytes {offset}-9/10', 'Content-Length':str(10-offset)}
            response.iter_content.return_value = blocks
            out, err = io.StringIO(), io.StringIO()
            out.isatty = lambda: tty
            with patch.object(archive.coord, 'public_session', return_value=session), \
                    patch.object(archive, 'product_url', return_value='offline'), \
                    patch.object(archive, 'time') as clock, patch('sys.stdout', out), patch('sys.stderr', err):
                session.__enter__.return_value = session
                clock.monotonic.side_effect = range(20)
                code = archive.main(args + options)
            return code, out.getvalue(), err.getvalue()
        code, log, err = run(0, [b'#ASDF12345'], ['--ids', '1', '--legacy'])
        self.assertEqual(code, 0, err)
        self.assertTrue(log.endswith('#1 verified\n'))
        code, log, err = run(0, [b'#ASDF'], ['--all'], True)
        self.assertEqual(code, 1)
        self.assertIn('Short response', err)
        self.assertRegex(log, r'\r +\r$')
        code, log, err = run(5, [b'12345'], ['--all'])
        self.assertEqual(code, 0, err)
        self.assertIn('[1/1] b.asdf', log)
        self.assertIn('File 10 B/10 B 100.0% | Total 20 B/20 B 100.0% | 5 B/s', log)
        self.assertEqual(session.get.call_args.kwargs['headers']['Range'], 'bytes=5-9')
        self.assertEqual(session.get.call_args.kwargs['headers']['If-Match'], '"v1"')
        self.assertEqual((self.cwd/'L2/F158/b.asdf').read_bytes(), b'#ASDF12345')

    def test_archive_retry_resume(self):
        import fcntl
        import requests
        import roman_archive as archive
        path = self.cwd.resolve()/'a.asdf'
        f = dict(id=64, name=path.name, size=10, uri=archive.coord.PREFIX+path.name)
        session = MagicMock()
        def response(code, offset=0, blocks=()):
            r = MagicMock(status_code=code)
            r.__enter__.return_value = r
            r.headers = {'ETag':'"v1"', 'Content-Range':f'bytes {offset}-9/10', 'Content-Length':str(10-offset)}
            r.iter_content.return_value = blocks
            return r

        def broken():
            yield b'#ASDF'
            raise requests.ConnectionError('private', ConnectionResetError(54, 'private'))

        session.get.side_effect = [response(206, 0, broken()), response(503),
                                   response(206, 5, [b'12']), response(206, 7, [b'345'])]
        def paused(delay):
            with archive.paths(path)[2].open('a') as lock, self.assertRaises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(archive.inspect(f, path)[1], 7 if delay == 4 else 5)

        out, err = io.StringIO(), io.StringIO()
        with patch.object(archive, 'product_url', side_effect=['private'+str(i) for i in range(4)]), \
                patch.object(archive, 'time', wraps=archive.time) as clock, \
                patch('sys.stdout', out), patch('sys.stderr', err):
            # Only intercept archive retries; other threads may also call time.sleep.
            sleep = clock.sleep = MagicMock(side_effect=paused)
            progress = archive.Progress(1, 1, f, 10, 20)
            self.assertEqual(archive.transfer(session, f, path, progress), 'verified')
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2, 4])
        for i, (call, offset) in enumerate(zip(session.get.call_args_list, [0, 5, 5, 7], strict=True)):
            self.assertEqual(call.args[0], 'private'+str(i))
            headers = call.kwargs['headers']
            self.assertEqual(headers['Range'], f'bytes={offset}-9')
            self.assertEqual(headers.get('If-Match'), '"v1"' if offset else None)
        self.assertIn('stream: ConnectionError / ConnectionResetError errno=54', err.getvalue())
        self.assertIn('range: HTTP 503', err.getvalue())
        self.assertIn('Short response', err.getvalue())
        self.assertNotIn('private', out.getvalue()+err.getvalue())
        self.assertEqual([n for _, n in progress.samples], [7, 10])
        self.assertIn('Total 20 B/20 B', progress.counters(10))
        self.assertEqual(path.read_bytes(), b'#ASDF12345')

    def test_archive_public_origin(self):
        import requests
        import roman_archive as a
        name = 'r01234' + '0'*14 + '_0001_wfi07_f158_cal.asdf'
        f = dict(id=1, access='PUBLIC', level='2', kind='cal', name=name,
                 size=10, uri=a.coord.PREFIX+name)
        key = 'roman/public/1234/L2/' + name
        self.assertEqual(a.public_key(f), key)
        for item in [dict(f,access='PRIVATE'),dict(f,level='1'),dict(f,uri='wrong'),dict(f,size=None)]:
            self.assertIsNone(a.public_key(item))
        for level, kind, suffix in [('3','coadd','coadd.asdf'),('4','cat','cat.parquet')]:
            other = 'r01234_p_v00000000000001_001m01x01y01_f158_' + suffix
            item = dict(f, level=level,kind=kind,name=other,uri=a.coord.PREFIX+other)
            self.assertEqual(a.public_key(item), 'roman/public/1234/L'+level+'/'+other)
        s = MagicMock()
        for error in [a.Invalid('HTTP 403'), a.Invalid('HTTP 401'), a.Invalid('HTTP 404'),
                      a.Transient('HTTP 429'), requests.exceptions.SSLError(), requests.exceptions.ProxyError()]:
            with patch.object(a,'product_url',side_effect=error), self.assertRaises(type(error)):
                a.resolve_public(s, f)
        s.get.assert_not_called()
        r = s.get.return_value.__enter__.return_value
        r.status_code = 200
        tag = '"'+hashlib.md5(b'#ASDF12345').hexdigest()+'"'
        xml = (f'<ListBucketResult xmlns="urn:test"><Name>stpubdata</Name><Prefix>{key}</Prefix>'
               f'<IsTruncated>false</IsTruncated><Contents><Key>{key}</Key><Size>10</Size>'
               f'<ETag>{tag}</ETag></Contents></ListBucketResult>').encode()
        with patch.object(a,'product_url',side_effect=requests.ConnectionError('private')):
            for bad in [b'bad', xml.replace(b'false',b'true'), xml.replace(b'10</Size>',b'11</Size>'),
                        xml.replace(b'</Key>',b'.other</Key>')]:
                r.raw.read.return_value = bad
                with self.assertRaises(a.Invalid):a.resolve_public(s,f)
            r.raw.read.return_value = xml
            with self.assertRaises(a.Invalid):a.resolve_public(s,f,'"changed"')
            self.assertEqual(a.resolve_public(s,f,tag)[:2], (a.PUBLIC_BUCKET+key,tag))
            path = self.cwd.resolve()/name
            part,state,_ = a.paths(path)
            part.write_bytes(b'#ASDF')
            a.checkpoint(state,dict(identity=a.identity(f),bytes=5,etag=tag,verified=False,
                                    sha256=hashlib.sha256(b'#ASDF').hexdigest(),md5=tag.strip('"')))
            obj = MagicMock(status_code=206)
            obj.__enter__.return_value = obj
            obj.headers={'ETag':tag,'Content-Range':'bytes 5-9/10','Content-Length':'5'}
            obj.iter_content.return_value = [b'12345']
            s.get.side_effect=[s.get.return_value,obj]
            self.assertEqual(a.transfer(s,f,path),'verified')
            self.assertEqual(s.get.call_args.kwargs['headers']['If-Match'],tag)
            self.assertEqual(s.get.call_args.kwargs['headers']['Range'],'bytes=5-9')
            self.assertEqual(path.read_bytes(),b'#ASDF12345')

    def test_archive_batch_incomplete(self):
        import roman_archive as a
        files=[dict(name=n,uri=a.coord.PREFIX+n,size=10,level='2',kind='cal',parents=['p'],
                    access='PUBLIC') for n in ('a.asdf','b.asdf')]
        path=self.cwd/'list.json'
        a.save(a.freeze(dict(schema=1,parents={'p':{'band':'F158'}},files=files)),path)
        args=['--manifest',str(path),'--out',str(self.cwd.resolve()),'--all','--download','--keep-going']
        for exc,count in [(a.Exhausted('temporary'),2),(a.Invalid('HTTP 403'),1)]:
            with patch.object(a,'transfer',side_effect=[exc,'verified']) as send, \
                 patch('sys.stdout',io.StringIO()) as out, patch('sys.stderr',io.StringIO()) as err:
                self.assertNotEqual(a.main(args),0)
                self.assertEqual(send.call_count,count)
                self.assertNotIn('Complete:',out.getvalue())
                if count==2:self.assertIn('retry IDs: 1',err.getvalue())

    def test_archive_retry_limits(self):
        import requests
        import roman_archive as archive
        path = self.cwd.resolve()/'a.asdf'
        f = dict(id=64, name=path.name, size=10, uri=archive.coord.PREFIX+path.name)
        session = MagicMock()
        response = session.get.return_value.__enter__.return_value
        response.status_code = 429
        with patch.object(archive, 'time', wraps=archive.time) as clock, patch('sys.stderr', new_callable=io.StringIO) as err:
            sleep = clock.sleep = MagicMock()
            with self.assertRaisesRegex(archive.Invalid, 'resolve: HTTP 429; retries exhausted'):
                archive.transfer(session, f, path)
            self.assertEqual(session.get.call_count, 4)
            self.assertEqual(sleep.call_count, 3)
            sleep.reset_mock()
            session.get.side_effect = [requests.Timeout('private'), requests.exceptions.SSLError('private')]
            with self.assertRaisesRegex(archive.Invalid, 'resolve: SSLError$'):
                archive.transfer(session, f, path)
            sleep.assert_called_once_with(1)
            self.assertIn('resolve: Timeout', err.getvalue())
            self.assertNotIn('private', err.getvalue())
            sleep.reset_mock()
            session.get.side_effect = None
            with patch.object(archive, 'product_url', return_value='private'):
                for code in (403, 412, 206):
                    response.status_code = code
                    response.headers = {}
                    with self.assertRaisesRegex(archive.Invalid, 'range:'):
                        archive.transfer(session, f, path)
                response.headers = {'ETag':'"v1"', 'Content-Range':'bytes 0-9/10', 'Content-Length':'10'}
                response.iter_content.side_effect = KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    archive.transfer(session, f, path)
                response.headers['ETag'] = '"v2"'
                with self.assertRaisesRegex(archive.Invalid, 'ETag mismatch'):
                    archive.transfer(session, f, path)
                response.headers['ETag'] = '"v1"'
                response.iter_content.side_effect = requests.exceptions.ChunkedEncodingError('private')
                with patch.object(archive, 'checkpoint', side_effect=OSError(28, 'private')):
                    with self.assertRaisesRegex(archive.Invalid, 'checkpoint: OSError errno=28$'):
                        archive.transfer(session, f, path)
            sleep.assert_not_called()
            self.assertFalse(path.exists())

    def test_distance_rank(self):
        import pandas as pd
        from phot_rank import ranked,attach
        from phot_named import choose
        t=pd.DataFrame(dict(source_id=['C000010','C000002','C000003'],distance_arcsec=[1.,.2,.2]))
        c=ranked(t)
        self.assertEqual(c.source_id.tolist(),['C000002','C000003','C000010'])
        self.assertEqual(choose(c,{'S0003':'A','S0001':'B'}).rank_id.tolist(),['S0003','S0001'])
        with self.assertRaises(ValueError):choose(c,{'S0001':'','C000002':''})
        self.assertEqual(attach(t.assign(band='F158',file='f'),c).rank_id.tolist(),c.rank_id.tolist())

    def test_named_selection(self):
        import pandas as pd
        from phot_named import selection, choose
        cat=pd.DataFrame({'source_id':['C000001','C000002']})
        path=self.cwd/'ids.csv'
        path.write_text('source_id,alias\nC000002,A\nC000001,B\n')
        shown=choose(cat,selection(None,path))
        self.assertEqual(shown.display.tolist(),['A (C000002)','B (C000001)'])
        path.write_text('C000002\n# comment\nC000001\n')
        self.assertEqual(list(selection(None,path)),shown.source_id.tolist())
        for ids in [['C000001','C000001'],['C000003'],['../x']]:
            with self.assertRaises(ValueError):choose(cat,selection(ids,None))

    def test_phot_entry(self):
        self.assertIn('--official', self.cli(ROOT/'roman.py',0,'phot','--help'))
        self.assertIn('radius',self.cli(ROOT/'roman.py',2,'phot','10','−20','--radius','0'))
        (self.cwd/'keep').write_text('keep')
        self.assertIn('empty',self.cli(ROOT/'roman.py',1,'phot','10','-20','--out','.'))
        self.assertEqual((self.cwd/'keep').read_text(),'keep')

    def test_phot_classes(self):
        from phot_compare import assess
        c=dict(flag='OK',flux_njy=99.,err_njy=2.)
        o=dict(psf_flags=0,image_flags=0,image_flags2=0,warning_flags=0,psf_flux=100.,psf_flux_err=3.)
        for x,y,expected in [(c,o,'A'),(dict(c,flux_njy=70),o,'B'),(c,None,'C'),(None,o,'D'),
                             (c,dict(o,psf_flags=1),'E'),(dict(c,flag='LOW_COVERAGE'),o,'E')]:
            self.assertEqual(assess(x,y,False,True,.2)[0],expected)
        self.assertEqual(assess(c,None,False,False,.2)[0],'E')
        self.assertFalse(assess(c,o,True,True,.2)[1])

    def test_phot_sky(self):
        from phot_compare import pair_indices
        from astropy.coordinates import SkyCoord
        c=SkyCoord([359.999999,0.000004],[0.,0.],unit='deg')
        o=SkyCoord([0.],[0.],unit='deg')
        pairs,a,b=pair_indices(c,o,.1)
        self.assertEqual(list(pairs),[0]);self.assertEqual(len(b[0]),2)
        self.assertAlmostEqual(pairs[0][1],.0036,places=6)
        self.assertFalse(pair_indices(c,o[:0],.1)[0])

    def test_preview_scale(self):
        text = self.cli(PREVIEW, 2, '0', '0', '--local', 'missing', '--scale', '0', '--out', 'out')
        self.assertIn('arcsec/pixel', text)
        self.assertFalse((self.cwd / 'out').exists())

    def test_l2_reject(self):
        for name, ra, reason in [('bad', '0', 'unique exact'), ('bad', '360', 'Invalid ICRS')]:
            text = self.cli(L2, 2, '--local', name, '--ra', ra, '--dec', '0', '--out', 'out')
            self.assertIn(reason, text)
            self.assertFalse((self.cwd / 'out').exists())

    def test_missing_frame(self):
        name = 'r' + '0'*19 + '_0001_wfi01_f106_cal.asdf'
        self.cli(L2, 1, '--local', name, '--ra', '0', '--dec', '0', '--out', 'out')
        row, = json.loads((self.cwd / 'out/run.json').read_text())['frames']
        self.assertEqual((row['requested'], row['status']), (name, 'ERROR'))
        self.assertIsNone(row['ap_sum'])
        self.assertIsNone(row['ap_sigma'])

    def test_unicode_minus(self):
        import roman_coord as coord
        dec = '\u221227.542513'
        self.assertEqual(coord.coordinate_float(dec), -27.542513)
        self.assertEqual(coord.coordinate_float('-27.542513'), -27.542513)
        with self.assertRaises(ValueError):
            coord.coordinate_float('27\u221254')
        # An empty local tree exercises both CLIs without making an archive request.
        for args in [('267.278701', dec), ('--ra', '267.278701', '--dec', dec)]:
            msg = self.cli(ROOT / 'roman.py', 1, *args, '--local', '.', '--plan')
            self.assertIn('No matching L2 coverage', msg)

    def test_unicode_minus_bounds(self):
        msg = self.cli(L2, 2, '267.278701', '\u221291', '--local', '.', '--plan')
        self.assertIn('Invalid ICRS', msg)

    def test_coordinates(self):
        import roman_coord as coord
        self.assertTrue(coord.inside((0.,0.), 'POLYGON ICRS 359 -1 1 -1 1 1 359 1'))
        self.assertFalse(coord.inside((10.,0.), 'CIRCLE ICRS 0 0 1'))
        self.assertNotEqual(coord.output(1,2,'l2'),coord.output(1,2.1,'l2'))
        self.assertEqual(coord.resolve(0,0,[self.cwd]),[])
        for ra,dec in [(360,0),(0,-91),(float('nan'),0)]:
            with self.assertRaises(ValueError):coord.validate(ra,dec)

    def test_mosaic_policy(self):
        from types import SimpleNamespace
        stage = load(MOSAIC)
        m = SimpleNamespace(data=np.array([1.,2,3,4,np.nan,5]), err=np.array([1.,1,1,1,1,0]),
                            dq=np.array([0,1,2,0,0,0]),dq2=np.array([0,0,0,1,0,0]))
        self.assertEqual(stage._mosaic_bad(m,'strict').tolist(), [False,True,True,True,True,True])
        # The resampler itself rejects bit 1 in official mode.
        bad = stage._mosaic_bad(m,'official') | ((m.dq & 1)!=0)
        self.assertEqual(bad.tolist(), [False,True,False,False,True,True])
        cfg=dict(ra=0,dec=0,files=[],l3_files=[],version='test',scale=.22,no_l3=True,
                 script='be98909d47ce362b456c10aa7ea578543091a332320c37500c17e653270eb0de')
        (self.cwd/'config.json').write_text(json.dumps(cfg))
        stage.prepare_output(self.cwd, dict(cfg,script='new',dq_policy='strict'),True)
        with self.assertRaisesRegex(ValueError,'dq_policy'):
            stage.prepare_output(self.cwd, dict(cfg,script='new',dq_policy='official'),True)

    def test_mosaic_help(self):
        self.assertIn('--no-l3', self.cli(MOSAIC, 0, '--help'))

    def test_output_modes(self):
        stage = load(MOSAIC)
        root = self.cwd / 'run'
        root.mkdir()
        cfg = dict(files=[], l3_files=[], scale=.22, version='test', script='v1',
                   no_l3=True, ra=0, dec=0)
        stage.prepare_output(root, cfg, False)
        with self.assertRaises(ValueError): stage.prepare_output(root, cfg, False)
        stage.prepare_output(root, cfg, True)
        for changed in (dict(ra=2), dict(scale=.3), dict(script='unverified')):
            with self.assertRaises(ValueError): stage.prepare_output(root, dict(cfg, **changed), True)
        (root/'keep').write_text('original')
        stage.prepare_output(root, cfg, False, True)
        old, = self.cwd.glob('run.backup-*')
        self.assertEqual((old/'keep').read_text(), 'original')
        self.assertFalse((root/'keep').exists())

    def test_protect_unrelated_files(self):
        stage = load(MOSAIC)
        (self.cwd/'keep').write_text('original')
        with self.assertRaises(ValueError): stage.check_output(self.cwd, overwrite=True)
        self.assertEqual((self.cwd/'keep').read_text(), 'original')

    def test_plot_only_no_discovery(self):
        data = dict(ra=10., dec=-27., scale=.22, files=[['r000_f158_cal.asdf']])
        (self.cwd/'config.json').write_text(json.dumps(data))
        args = ('10', '-27', '--plot-only', '--out', '.')
        self.assertIn('Missing completed band FITS', self.cli(MOSAIC, 2, *args))
        self.assertIn('Coordinate mismatch', self.cli(MOSAIC, 2, '11', *args[1:]))
        self.assertIn('not allowed', self.cli(MOSAIC, 2, *args, '--overwrite'))

    def test_rgb_recipes(self):
        from wfi_rgb import recipes
        six = 'F062 F106 F129 F158 F184 F213'.split()
        modes, skipped = recipes(six, mode='all')
        self.assertFalse(skipped)
        self.assertEqual(list(modes), ['nir','wide','galactic','multi'])
        self.assertEqual(recipes(six)[0]['nir'], (('F213',),('F158',),('F106',)))
        self.assertEqual(recipes(six, ['F106','F184','F062'])[0]['custom'],
                         (('F106',),('F184',),('F062',)))
        self.assertEqual(recipes(six[:2]), ({},{}))
        self.assertEqual(recipes(six[:3], mode='all')[0]['auto'], (('F129',),('F106',),('F062',)))
        with self.assertRaises(ValueError): recipes(six, ['F213','F213','F106'])
        with self.assertRaises(ValueError): recipes(six[:3], mode='nir')

    def test_rgb_selected_mask_and_order(self):
        from wfi_rgb import render_maps
        from PIL import Image
        from unittest.mock import patch
        from matplotlib.figure import Figure
        data = {k:np.zeros((12,12),dtype='f') for k in ('F062','F106','F158','F213')}
        data['F062'][0,0] = np.nan
        data['F158'][2,2] = np.nan
        for i,b in enumerate(('F106','F158','F213')): data[b][1,i] = 10.
        with patch.object(Figure, 'savefig'):
            render_maps(data,self.cwd,.22,None,'Test', ['F106','F158','F213'])
        with Image.open(self.cwd/'RGB_clean.png') as im: rgba=np.array(im)[::-1]
        self.assertEqual(rgba[0,0,3],255)
        self.assertEqual(rgba[2,2,3],0)
        np.testing.assert_array_equal(rgba[1,:3,:3].argmax(1),[0,1,2])

    def test_context(self):
        for module in (load(MOSAIC), load(ROOT / 'official_core.py')):
            count = module._official_coverage
            weights = np.array([[0., 1., 1., 1.]])
            np.testing.assert_array_equal(count([[0, 1, 2, 3]], weights, 2), [[0, 1, 1, 2]])
            self.assertEqual(count([[[0xffffffff]], [[1]]], np.ones((1, 1)), 33).item(), 33)
            for bits, msg in [([0, 1, 2, 4], 'unexpected input IDs'),
                              ([0, 1, 1, 1], 'no pixels'), ([1, 1, 2, 3], 'disagreement')]:
                with self.assertRaisesRegex(ValueError, msg):
                    count([bits], weights, 2)

if __name__=='__main__': unittest.main()