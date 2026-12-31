"""Offline PID CLI regression. Synthetic responses only, including subprocesses."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import roman_archive as archive
else:
    import roman_archive as archive

ROOT = Path(__file__).resolve().parent
ARGS = 'archive --pid 1043 --level 2 --kind cal --save PID1043.json --out ./data --plan'.split()
# Instrument only the temporary child interpreter. Block network below requests.
HOOK = '''
import sys, os, time, threading, json
from pathlib import Path

def deny(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        os._exit(92)
sys.addaudithook(deny)
import roman_coord as c
from test_programs import ca, wf
from contextlib import nullcontext
from types import SimpleNamespace
c.public_session = lambda: nullcontext(SimpleNamespace())
keys = ['k%03d'%i for i in range(81)]
mode = os.environ['FIXTURE_MODE']
def backoff(n):
    print('TEST_SLEEP', n, file=sys.stderr, flush=True)
c._retry_sleep = backoff
lock = threading.Lock()
active = 0

def fixture(session, url, **kwargs):
    global active
    if mode == 'offline': os._exit(93)
    source = sys.argv[sys.argv.index('--source')+1] if '--source' in sys.argv else 'both'
    if (source == 'wfi' and url == c.CAOM) or (source == 'caom' and url == c.SEARCH): os._exit(96)
    session.audit.append(dict(url=url, query=kwargs))
    if url == c.CAOM:
        return dict(status='COMPLETE', data=[ca(k,'1043') for k in reversed(keys)],
            paging=dict(page=1, pageSize=1000, rows=81, rowsTotal=81, rowsFiltered=81, pagesFiltered=1))
    if url == c.SEARCH:
        rows = [wf(k,1043) for k in keys]
        if mode == 'mismatch':
            return dict(search_params=dict(target='PRIVATE', offset=-1, sort_by=['PRIVATE']),
                        messages=['PRIVATE'], results=rows*13, totalResults=81)
        if mode == 'changed': rows[0]['ArchiveFileID'] = 'changed'
        return dict(search_params=kwargs['json'], results=rows, totalResults=len(rows))
    if url != c.LIST_API: os._exit(94)
    batch = kwargs['params']['dataset_ids'].split(',')
    with lock:
        active += 1
        print('TEST_BATCH', batch[0], active, file=sys.stderr, flush=True)
    try:
        time.sleep(.12 if batch[0]=='k000' else .035)
        if mode == 'recover' and batch[0]=='k020':
            import requests
            if len(session.audit)==1: raise requests.ConnectTimeout('PRIVATE')
            if len(session.audit)==2: raise requests.ReadTimeout('PRIVATE')
        if mode == 'http' and batch[0]=='k020': raise c.Invalid('HTTP 503')
        if mode == 'fail' and batch[0]=='k020': raise TimeoutError()
        if mode == 'stop' and batch[0]=='k020': os._exit(95)
        rows = []
        for k in batch:
            for suffix,level in [('cat','4'),('cal','2')]:
                name = k+'_'+suffix+'.asdf'
                rows.append(dict(dataset=k, filename=name, jdaviz_uri=c.PREFIX+name,
                    access='PUBLIC', size=12, category=level, file_suffix=suffix))
        if mode == 'bad' and batch[0]=='k020': rows[0]['size']=None
        if mode == 'conflict' and batch[0]=='k020':
            rows[0].update(filename='k000_cat.asdf', jdaviz_uri=c.PREFIX+'k000_cat.asdf', size=99)
        return dict(products=rows)
    finally:
        with lock: active -= 1
c.get = fixture
'''


class PIDInventory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/'sitecustomize.py').write_text(HOOK)
        self.cache = self.root/'.PID1043.json.products'
        self.target = self.root/'PID1043.json'

    def cli(self, mode, code=0, args=ARGS):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(self.root), str(ROOT)]),
                   FIXTURE_MODE=mode, PYTHONDONTWRITEBYTECODE='1')
        run = subprocess.run([sys.executable, '-B', str(ROOT/'roman.py'), *args],
                             cwd=self.root, env=env, text=True, capture_output=True, timeout=30)
        self.assertEqual(run.returncode, code, run.stderr)
        calls = [line.split() for line in run.stderr.splitlines() if line.startswith('TEST_BATCH ')]
        self.peak = max([int(t[2]) for t in calls], default=0)
        self.err = run.stderr
        self.out = run.stdout
        return [t[1] for t in calls]

    def test_failure_resume_replay(self):
        self.assertCountEqual(self.cli('fail', 1), ['k000','k020','k020','k020','k040','k060','k080'])
        self.assertEqual(self.peak, 4)
        self.assertFalse(self.target.exists())
        self.assertEqual(len(list(self.cache.glob('batch*.json'))), 4)
        partial = next(self.root.glob('*.partial-*.json'))
        m = archive.load(json.loads(partial.read_bytes()))
        self.assertTrue(any('TimeoutError' in g for g in m['gaps']))
        self.assertEqual([r['retry_delay_s'] for r in m['requests'] if 'error' in r], [1,2,None])
        self.assertEqual(self.cli('ok'), ['k020'])
        self.assertIn('resumed 4', self.err)
        self.assertRegex(self.err, r'ETA \d+\.\ds')
        self.assertNotIn('ETA', self.out)
        self.assertIn('Selected 81/162', self.out)
        self.assertFalse(self.cache.exists())
        self.assertTrue(partial.exists())
        m = archive.load(json.loads(self.target.read_bytes()))
        self.assertFalse(m['gaps'])
        self.assertEqual([r['url'] for r in m['requests'][:2]], [archive.coord.CAOM, archive.coord.SEARCH])
        self.assertEqual(sum(bool(r.get('resumed')) for r in m['requests']), 4)
        self.assertEqual([r['query']['params']['dataset_ids'][:4] for r in m['requests'][2:]],
                         ['k000','k020','k040','k060','k080'])
        names = [f['name'] for f in m['files']]
        self.assertEqual(names, sorted(names))
        for filename, n in [('PID1043.csv',162), ('PID1043_summary.csv',2)]:
            with (self.root/filename).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), n)
        self.cli('offline', args='archive --manifest PID1043.json --level 2 --kind cal --out ./data --plan'.split())
        self.assertIn('Selected 81/162', self.out)
        self.cli('offline', 1)  # reject existing destination before queries
        self.assertFalse((self.root/'data').exists())

    def test_kill_and_serial(self):
        args = ARGS + ['--workers','1']
        self.cli('stop', 95, args)
        self.assertEqual(len(list(self.cache.glob('batch*.json'))), 1)
        self.assertEqual(self.cli('ok', args=args), ['k020','k040','k060','k080'])
        self.assertEqual(self.peak, 1)

    def test_changed_index(self):
        self.cli('fail', 1)
        self.assertEqual(len(self.cli('changed')), 5)

    def test_conflict(self):
        self.cli('conflict', 1)
        self.assertEqual(len(list(self.cache.glob('batch*.json'))), 3)
        self.assertCountEqual(self.cli('ok'), ['k000', 'k020'])

    def test_serial_equivalence(self):
        self.cli('ok')
        serial = ['serial.json' if x == 'PID1043.json' else x for x in ARGS]
        self.cli('ok', args=serial + ['--workers','1'])
        a, b = [archive.load(json.loads(p.read_bytes())) for p in (self.target, self.root/'serial.json')]
        for field in ('files', 'requests', 'gaps', 'parents', 'sources'):
            self.assertEqual(a[field], b[field])
        self.assertEqual(self.target.with_suffix('.csv').read_bytes(), (self.root/'serial.csv').read_bytes())

    def test_corrupt_and_incomplete(self):
        self.cli('bad', 1)
        self.assertEqual(len(list(self.cache.glob('batch*.json'))), 4)
        (self.cache/'batch-00000000.json').write_text('{')
        self.assertCountEqual(self.cli('ok'), ['k000', 'k020'])

    def test_source_isolation(self):
        for source, url in [('wfi', archive.coord.SEARCH), ('caom', archive.coord.CAOM)]:
            args = [source+'.json' if x=='PID1043.json' else x for x in ARGS]
            self.cli('ok', args=args+['--source', source])
            m = archive.load(json.loads((self.root/(source+'.json')).read_bytes()))
            self.assertEqual((m['source'], m['scope']), (source, 'single-index'))
            self.assertEqual(list(m['sources']), [source.upper()])
            self.assertEqual(m['endpoints'], [url, archive.coord.LIST_API])
            self.assertEqual([r['url'] for r in m['requests']], [url]+[archive.coord.LIST_API]*5)
            self.assertIn(source.upper()+' only', self.err)
            self.cli('offline', args=['archive','--manifest',source+'.json','--plan'])
            self.assertIn(source.upper()+' only', self.err)

    def test_checkpoint_namespaces(self):
        from hashlib import sha256
        self.cli('bad', 1)
        m = archive.load(json.loads(next(self.root.glob('*.partial-*.json')).read_bytes()))
        self.assertEqual(m['source'], 'both')
        old = [1, m['endpoints'], m['pids'], m['parents']]
        key = sha256(json.dumps(old, sort_keys=True, separators=(',',':')).encode()).hexdigest()
        cached = next(self.cache.glob('batch*.json'))
        self.assertEqual(json.loads(cached.read_bytes())['payload']['index'], key)
        for source in ('wfi','caom'):
            self.assertEqual(len(self.cli('bad', 1, ARGS+['--source',source])), 5)
            self.assertTrue(cached.exists())
        self.assertEqual(self.cli('ok', args=ARGS+['--source','both']), ['k020'])
        for source in ('wfi','caom'):
            self.assertEqual(len(list(Path(str(self.cache)+'.'+source).glob('batch*.json'))), 4)

    def test_wfi_partial(self):
        self.assertEqual(self.cli('mismatch', 1, ARGS+['--source','wfi']), [])
        self.assertFalse(self.target.exists())
        raw = next(self.root.glob('*.partial-*.json')).read_text()
        m = archive.load(json.loads(raw))
        self.assertNotIn('PRIVATE', raw+self.err+self.out)
        for field in ('messages','target','offset','sort_by','results'):
            self.assertIn(field, m['gaps'][0])
            self.assertIn(field, self.err)
        self.assertEqual(len(self.cli('mismatch', 1)), 5)
        self.assertFalse(self.target.exists())

    def test_retries(self):
        self.assertEqual(len(self.cli('http', 1, ARGS+['--source','caom'])), 5)
        self.assertNotIn('TEST_SLEEP', self.err)
        self.assertEqual(self.cli('recover', args=ARGS+['--source','caom']), ['k020']*3)
        self.assertEqual([x for x in self.err.splitlines() if x.startswith('TEST_SLEEP')],
                         ['TEST_SLEEP 1','TEST_SLEEP 2'])
        raw = self.target.read_text()
        self.assertNotIn('PRIVATE', raw+self.err+self.out)
        m = archive.load(json.loads(raw))
        self.assertEqual([r['error'] for r in m['requests'] if 'error' in r], ['ConnectTimeout','ReadTimeout'])
        self.assertFalse(m['gaps'])

    def test_wrapped_read_timeout(self):
        from unittest.mock import patch, Mock
        from urllib3.exceptions import ReadTimeoutError
        import requests
        c = archive.coord
        session = Mock(audit=[])
        session.request.side_effect = requests.ConnectionError(ReadTimeoutError(None, '/', 'PRIVATE'))
        with patch.object(c, '_retry_sleep') as pause:
            rows, errors = c.fetch_products(session, ['a','b'])
        self.assertEqual((rows,len(errors),session.request.call_count), ([],2,3))
        self.assertEqual([x.args[0] for x in pause.call_args_list], [1,2])
        self.assertEqual([r['query']['params']['dataset_ids'] for r in session.audit], ['a,b']*3)
        self.assertNotIn('PRIVATE', str(session.audit)+str(errors))

    def test_source_guard(self):
        for args in ('', '--pid 1043 --manifest missing.json', '1 2 --pid 1043', '--pid 1043 --info',
                     '--pid 1043 --list-pids', '--pid 1043 --batch missing.csv', '--pid 1043 --download'):
            self.cli('offline', 2, ['archive', *args.split(), '--source','both'])
            self.assertIn('--source requires a live PID inventory', self.err)

    def test_guard(self):
        self.cli('offline', 2, ARGS + ['--workers','9'])
        self.cache.mkdir()
        foreign = self.cache/'batch-00000000.json'
        foreign.write_text('not ours')
        self.cli('ok', 1)
        self.assertEqual(foreign.read_text(), 'not ours')
