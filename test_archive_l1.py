import unittest
from unittest.mock import MagicMock
from roman_archive import product_url,Invalid
import roman_coord as coord
class TestOrigin(unittest.TestCase):
    name='r0108909002001002027_0001_wfi05_f106_uncal.asdf'
    host='roman-hlpp-arch-stor-l1-ops.s3.us-east-1.amazonaws.com'
    def resolve(self,url,**kw):
        f=dict(name=self.name,uri=coord.PREFIX+self.name,access='PUBLIC',level='1',kind='uncal');f.update(kw)
        s=MagicMock();r=s.get.return_value.__enter__.return_value
        r.status_code=200;r.headers={'Content-Type':'application/json'};r.json.return_value={'url':url}
        self.assertEqual(product_url(s,f),url)
    def test_l1(self):self.resolve('https://'+self.host+':443/example_key/'+self.name+'?test=1')
    def test_old(self):self.resolve('https://stpubdata.s3.amazonaws.com/roman/public/1089/L1/'+self.name)
    def test_reject(self):
        u='https://'+self.host+':443/key/'+self.name
        for bad in [u+'x',u+'#x',u.replace('https','http'),u.replace(':443',':80'),u.replace(':443','.other:443'),u.replace('key','..'),u.replace('key','%2e%2e'),u.replace('key','x%2Fy'),u.replace('key','a/b'),u.replace('key',''),u.replace('https://','https://x@')]:
            with self.subTest(bad=bad), self.assertRaises(Invalid):self.resolve(bad)
        for kw in [dict(level='2'),dict(kind='cal'),dict(access='PRIVATE'),dict(uri='x')]:
            with self.subTest(kw=kw), self.assertRaises(Invalid):self.resolve(u,**kw)
    def test_resolution_retries(self):
        import requests
        import roman_archive as a
        from unittest.mock import patch, call
        f = dict(id=13, level='1', name=self.name, kind='uncal', access='PUBLIC',
                 uri=coord.PREFIX+self.name, size=123)
        self.assertIsNone(a.public_key(f))
        with patch.object(a.time, 'sleep') as sleep, patch.object(a, 'resolve_public') as resolve:
            resolve.side_effect = requests.ConnectionError('private url')
            with self.assertRaises(a.Exhausted) as raised:
                a.probe_origin(None, f, None)
            self.assertNotIn('private url', str(raised.exception))
            self.assertEqual(resolve.call_count, 4)
            self.assertEqual(sleep.call_args_list, [call(1), call(2), call(4)])
            resolve.side_effect = [requests.Timeout(), ('ok', None, 'MAST')]
            self.assertEqual(a.probe_origin(None, f, None)[2], 'MAST')
            for error in (requests.exceptions.ProxyError(), requests.exceptions.SSLError(), a.Invalid('HTTP 403')):
                resolve.reset_mock()
                resolve.side_effect = error
                with self.assertRaises(type(error)):
                    a.probe_origin(None, f, None)
                self.assertEqual(resolve.call_count, 1)
    def test_astroquery_gateway(self):
        import roman_archive as a
        f=dict(name=self.name,uri=coord.PREFIX+self.name,access='PUBLIC',level='1',kind='uncal')
        s=MagicMock(); s.roman_resolver='auto'
        r=s.get.return_value.__enter__.return_value
        r.status_code=302
        u='https://'+self.host+'/example_key/'+self.name+'?test=1'
        r.headers={'Location':u}
        self.assertEqual(a.resolve_public(s,f,'previous'),(u,'previous','MAST Astroquery'))
        s.get.assert_called_once()
        self.assertIn('/roman_wfi/api/v0.1/retrieve_product?',s.get.call_args.args[0])
        self.assertFalse(s.get.call_args.kwargs['allow_redirects'])
        self.assertTrue(s.get.call_args.kwargs['stream'])
        r.headers={'Location':u+'#bad'}
        with self.assertRaises(Invalid):a.resolve_public(s,f)
        r.status_code=403
        with self.assertRaisesRegex(Invalid,'403'):a.resolve_public(s,f)
        r.status_code=503
        with self.assertRaises(a.Transient):a.resolve_public(s,f)

    def test_legacy_resolver(self):
        import roman_archive as a
        f=dict(name=self.name,uri=coord.PREFIX+self.name,access='PUBLIC',level='1',kind='uncal')
        s=MagicMock(); s.roman_resolver='legacy'
        r=s.get.return_value.__enter__.return_value
        r.status_code=200;r.headers={'Content-Type':'application/json'}
        u='https://'+self.host+'/example_key/'+self.name
        r.json.return_value={'url':u}
        self.assertEqual(a.resolve_public(s,f),(u,None,'MAST'))
        self.assertEqual(s.get.call_args.args[0],a.API)
    def test_bounded_timeout(self):
        import requests
        for url, count in [(coord.CAOM, 2), (coord.SEARCH, 1)]:
            s = MagicMock()
            s.audit = []
            s.request.side_effect = requests.Timeout()
            with self.assertRaises(requests.Timeout):
                coord.get(s, url)
            self.assertEqual(s.request.call_count, count)
