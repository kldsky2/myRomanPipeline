import unittest, json, tempfile, os
from pathlib import Path
from unittest.mock import patch
import roman_archive as ar

class Access(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name).resolve(); self.store=self.base/'shared';self.store.mkdir()
        key='r0105403003001001008_0001_wfi16_f062'
        name=key+'_cal.asdf';self.src=self.store/name
        self.src.write_bytes(b'test')
        self.out=self.base/'data';self.dest=self.out/'L2'/'F062'/name
        self.man=self.base/'a.json'
        f=dict(name=name,size=4,kind='cal',level='2',access='PUBLIC',uri=ar.coord.PREFIX+name,parents=[key])
        self.man.write_text(json.dumps(ar.freeze(dict(schema=1,files=[f],parents={key:dict(band='F062')}))))
        self.args=['--manifest',str(self.man),'--out',str(self.out)]
        self.link=['--link','--from',str(self.store)]

    def test_repeat_and_guard(self):
        for _ in range(2):self.assertEqual(ar.main(self.args+self.link),0)
        self.assertTrue(self.dest.is_symlink());self.assertTrue(self.dest.samefile(self.src))
        with self.assertRaises(ar.Invalid):ar.paths(self.dest)
        self.src.unlink();self.assertNotEqual(ar.main(self.args+self.link),0)
        self.assertTrue(self.dest.is_symlink())

    def test_repair(self):
        self.assertEqual(ar.main(self.args+self.link),0)
        moved=self.base/'new';self.store.rename(moved)
        self.assertEqual(ar.main(self.args+['--link','--repair','--from',str(moved)]),0)
        self.assertTrue(self.dest.samefile(moved/self.src.name))

    def test_route(self):
        from roman_discovery import route
        self.assertEqual(route(['--read','DIR'])[0],'daily')
        self.assertEqual(route(['2026-12-20','--pid','1054'])[0],'daily')
        self.assertEqual(route(['1','-30','--date','2026-12-20'])[1][-1],'2026-12-21')
        with self.assertRaises(ValueError):route(['--read','DIR','--download'])

    def test_conflict(self):
        self.dest.parent.mkdir(parents=True);self.dest.write_bytes(b'old')
        self.assertNotEqual(ar.main(self.args+self.link),0);self.assertEqual(self.dest.read_bytes(),b'old')

    def test_no_fallback(self):
        self.src.unlink()
        with patch.object(ar.coord,'public_session',side_effect=AssertionError):
            self.assertNotEqual(ar.main(self.args+self.link),0)
            self.assertFalse(self.dest.is_symlink())
            self.assertEqual(ar.main(self.args+['--cloud']),0)
            self.assertFalse(self.dest.exists());self.assertTrue((self.out/'data_access.json').is_file())
