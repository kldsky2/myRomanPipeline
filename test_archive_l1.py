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
    def test_bounded_timeout(self):
        import requests
        for url, count in [(coord.CAOM, 2), (coord.SEARCH, 1)]:
            s = MagicMock()
            s.audit = []
            s.request.side_effect = requests.Timeout()
            with self.assertRaises(requests.Timeout):
                coord.get(s, url)
            self.assertEqual(s.request.call_count, count)
