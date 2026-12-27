"""Synthetic offline engineering tests, not a Gaia science validation."""
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from astropy.table import Table, MaskedColumn
import gaia_store as g


def votable(table, tail=b''):
    buf = io.BytesIO()
    table.write(buf, format='votable')
    return buf.getvalue().replace(b'<RESOURCE type="results">',
        b'<RESOURCE type="results"><INFO name="QUERY_STATUS" value="OK"/>').replace(
        b'</RESOURCE>', tail + b'</RESOURCE>')


class Store(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.columns = {'dr3': g.REQUIRED + ['ruwe'], 'dr4': g.REQUIRED.copy()}
        self.queries = []
        mock = patch.object(g.requests.Session, 'post', side_effect=self.reply)
        self.post = mock.start()
        self.addCleanup(mock.stop)

    def reply(self, url, *, data, timeout, stream, allow_redirects):
        self.assertEqual(url, g.TAP)
        self.assertFalse(allow_redirects)
        self.assertTrue(timeout and stream)
        q = data['QUERY']
        self.queries.append(q)
        r = 'dr4' if 'gaiadr4.' in q else 'dr3'
        if 'TAP_SCHEMA.tables' in q:
            t = Table(names=['TABLE_NAME'], dtype=['U40'])
            if r in self.columns:
                t.add_row([g.TABLES[r]])
        elif 'TAP_SCHEMA.columns' in q:
            t = Table({'COLUMN_NAME': self.columns[r]})
        else:
            self.assertIn('TOP ' + data['MAXREC'] + ' ', q)
            t = Table({k: [1.0, 2.0] for k in self.columns[r]})
            t['source_id'] = [2**60 + 1, 2**60 + 2]
            t['ra'] = [359.8, 0.1]
            t['dec'] = [0., 0.]
            t['pmra'] = MaskedColumn([0., 1.], mask=[True, False], unit='mas/yr')
        response = MagicMock(status_code=200)
        response.__enter__.return_value = response
        response.iter_content.return_value = [votable(t)]
        return response

    def get(self, release='latest', **kwargs):
        return g.fetch(self.cache, release, 359.9, 0, 0.5, **kwargs)

    @patch('gaia_store.time.sleep')
    def test_transient_metadata(self, sleep):
        busy = MagicMock(status_code=503, headers={'Retry-After':'2'})
        busy.__enter__.return_value = busy
        success = self.reply(g.TAP, data={'QUERY':'SELECT table_name FROM TAP_SCHEMA.tables'},
                             timeout=1, stream=True, allow_redirects=False)
        self.post.side_effect = [busy, success]
        self.assertEqual(g._names('tables','table_name',g.TABLES['dr3']),{g.TABLES['dr3']})
        self.assertEqual(sleep.call_count,1)
        self.assertGreaterEqual(sleep.call_args.args[0],2)

    @patch('gaia_store.time.sleep')
    def test_service_pause(self, sleep):
        busy = MagicMock(status_code=503, headers={})
        busy.__enter__.return_value = busy
        self.post.side_effect = lambda *a,**k:busy
        result = g.versions(self.cache, online=True)
        self.assertIsNone(result['latest'])
        self.assertEqual(self.post.call_count,3)
        self.assertEqual(result['releases']['dr3']['status'],'not_probed')
        self.assertEqual(sleep.call_count,2)
        self.post.reset_mock()
        busy.headers={'Retry-After':'600'}
        with self.assertRaises(g.Unreachable):
            self.get('dr4',online=True)
        self.assertEqual(self.post.call_count,1)
        busy.status_code=400
        with self.assertRaises(g.TapError):
            self.get('dr4',online=True)
        self.assertEqual(self.post.call_count,2)

    def test_offline(self):
        self.assertIsNone(g.versions(self.cache)['latest'])
        with self.assertRaises(FileNotFoundError):
            self.get()
        for options in [dict(refresh=True), dict(pin='../'), dict(limit=0)]:
            with self.assertRaises(ValueError):
                self.get(**options)
        for args in [(360, 0, 1), (0, -91, 1), (0, 0, float('nan'))]:
            with self.assertRaises(ValueError):
                g.fetch(self.cache, 'dr3', *args, online=True)
        self.post.assert_not_called()

    def test_wrap_and_raw(self):
        t, m = self.get('dr3', online=True)
        json.dumps(m, allow_nan=False)
        self.assertIn('ruwe', m['fields'])
        self.assertNotIn('parallax', m['query'])
        self.assertEqual(hashlib.sha256(Path(m['path']).read_bytes()).hexdigest(), m['sha256'])
        t['ra'][0] = 0
        self.post.reset_mock()
        raw, again = g.fetch(self.cache, 'latest', 0.1, 0, 0.1)
        self.assertEqual(again, m)
        self.assertEqual(len(raw), 2)
        self.assertEqual(raw['ra'][0], 359.8)
        self.assertEqual(raw['source_id'][0], 2**60 + 1)
        self.assertTrue(raw['pmra'].mask[0])
        self.assertIsNotNone(raw['pmra'].unit)
        with self.assertRaises(FileNotFoundError):
            g.fetch(self.cache, 'dr3', 0.1, 0, 0.31)
        with self.assertRaises(FileNotFoundError):
            self.get('dr4')
        self.post.assert_not_called()

    def test_latest_and_pin(self):
        _, old = self.get('dr3', online=True)
        _, new = self.get(online=True)
        self.assertEqual(new['release'], 'dr4')
        self.assertEqual(new['fields'], g.REQUIRED)
        self.assertEqual(self.get()[1], new)
        self.assertEqual(self.get(pin=old['sha256'])[1], old)
        _, refreshed = self.get('dr4', online=True, refresh=True)
        self.assertNotEqual(new['sha256'], refreshed['sha256'])
        self.assertEqual(self.get('dr4', pin=new['sha256'])[1], new)
        inventory = g.versions(self.cache)
        json.dumps(inventory, allow_nan=False)
        self.assertEqual(len(inventory['releases']['dr4']['cached']), 2)

    def test_corruption(self):
        _, m = self.get(online=True)
        path = Path(m['path'])
        path.write_bytes(path.read_bytes().replace(b'359.9', b'359.1'))
        with self.assertRaises(FileNotFoundError):
            self.get(pin=m['sha256'])
        self.assertTrue(g.versions(self.cache)['releases']['dr4']['invalid'])

    def test_failed_publication(self):
        with patch.object(g, '_load', side_effect=ValueError('Invalid snapshot')):
            with self.assertRaisesRegex(ValueError, 'Invalid snapshot'):
                self.get('dr3', online=True, refresh=True)
        self.assertFalse([p for p in self.cache.rglob('*') if p.is_file()])

    def test_pin_never_substitutes(self):
        _, m = self.get('dr3', online=True)
        self.post.reset_mock()
        with self.assertRaises(FileNotFoundError):
            self.get('dr3', online=True, pin='0' * 64)
        with self.assertRaises(ValueError):
            self.get('dr3', online=True, refresh=True, pin=m['sha256'])
        with self.assertRaises(FileNotFoundError):
            self.get('dr3', limit=1)
        self.post.assert_not_called()

    def test_verified_latest_and_new_field(self):
        self.get(online=True)
        self.queries.clear()
        self.columns['dr4'].append('parallax')
        _, m = self.get(online=True)
        self.assertIn('TAP_SCHEMA.columns', self.queries[1])
        self.assertIn('parallax', m['fields'])
        self.assertNotIn('ruwe', m['fields'])

    def test_missing_and_unreachable(self):
        del self.columns['dr4']
        with self.assertRaises(g.MissingTable):
            self.get('dr4', online=True)
        self.assertEqual(self.get(online=True)[1]['release'], 'dr3')
        self.post.side_effect = g.requests.Timeout()
        with self.assertRaises(g.Unreachable):
            self.get(online=True)
        info = g.versions(self.cache, online=True)
        self.assertIsNone(info['latest'])
        self.assertEqual(info['releases']['dr4']['status'], 'unreachable')

    def test_incompatible(self):
        self.columns['dr4'].remove('pmra')
        with self.assertRaises(g.TapError):
            self.get('dr4', online=True)
        self.assertEqual(g.versions(self.cache, online=True)['latest'], 'dr3')

    def test_limit_and_overflow(self):
        with self.assertRaisesRegex(g.TapError, 'Row limit'):
            self.get(online=True, limit=1)
        for status in ('ERROR', 'OVERFLOW'):
            tail = f'<INFO name="QUERY_STATUS" value="{status}"/>'.encode()
            with self.assertRaisesRegex(g.TapError, status):
                g._decode(votable(Table({'x': [1]}), tail), 2)
        self.assertFalse(list(self.cache.rglob('*.ecsv')))
