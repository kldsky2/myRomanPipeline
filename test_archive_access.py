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
        for args in ([], ['--verbose'], ['--history'], ['--update'], ['--future'],
                     ['2026-12-20', '--manifest', 'target.json']):
            self.assertEqual(route(args), ('daily', args))
        for args in (['--pid', '1054'], ['--manifest', 'target.json'], ['-h']):
            self.assertEqual(route(args), ('archive', args))
        self.assertEqual(route(['--read','DIR'])[0],'daily')
        self.assertEqual(route(['2026-12-20','--pid','1054'])[0],'daily')
        self.assertEqual(route(['1','-30','--date','2026-12-20'])[1][-1],'2026-12-21')
        with self.assertRaises(ValueError):route(['--read','DIR','--download'])
        for args in (['--save','a.json','--save=b.json'], ['--date','2026-12-20','--date','2026-12-21']):
            with self.assertRaises(ValueError):route(args)
        from roman import ARCHIVE_HELP
        self.assertIn('--help-all', ARCHIVE_HELP)
        for flag in ('--resolver','--plan','--legacy','--workers','--before'):
            self.assertNotIn(flag, ARCHIVE_HELP)

    def test_nexus_layout(self):
        import roman_access as access
        mount=self.base/'bucket';public=mount/'roman/public'
        frame='r0105401002001001001_0001_wfi01_f146'
        tile='r01054_p_v01002001001001_267m27x29y34_f146'
        files=[]
        for level,stem,suffixes in [('2',frame,'cal.asdf wcs.asdf preview.png thumb.png'),
                                    ('3',tile,'coadd.asdf asn.json preview.png thumb.png'),
                                    ('4',frame,'cat.parquet segm.asdf')]:
            for suffix in suffixes.split():
                name=stem+'_'+suffix
                real=public/'1054'/('L'+level)/name
                real.parent.mkdir(parents=True,exist_ok=True);real.write_bytes(b'test')
                files.append(dict(name=name,size=4,level=level,kind=suffix.split('.')[0],
                                  access='PUBLIC',uri=ar.coord.PREFIX+name,parents=[stem]))
        self.man.write_text(json.dumps(ar.freeze(dict(schema=1,files=files,parents={
            frame:dict(band='F146'),tile:dict(band='F146')}))))
        with patch.object(access,'NEXUS',mount),patch.dict(os.environ,ROMAN_LINK_ROOT=''), \
             patch.object(ar.coord,'public_session',side_effect=AssertionError):
            self.assertEqual(ar.main(self.args+['--link']),0)
            for f in files:
                dest=self.out/('L'+f['level'])/'F146'/f['name']
                self.assertTrue(dest.is_symlink());self.assertTrue(dest.samefile(public/'1054'/('L'+f['level'])/f['name']))
            other=self.base/'other'
            self.assertNotEqual(ar.main(self.args[:2]+['--out',str(other),'--link','--from',str(self.store)]),0)
            self.assertFalse(any(p.is_symlink() for p in other.rglob('*')))
            self.assertIsNone(access.mounted_key(dict(files[0],level='1')))
            self.assertIsNone(access.mounted_key(dict(files[0],level='3')))
            self.assertIsNone(ar.public_key(files[1]))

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
