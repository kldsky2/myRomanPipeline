"""Offline, tiny engineering fixtures only. No official package downloads."""
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import roman_doctor_refs as refs


def bundle(entries):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as archive:
        for name, value in entries:
            info = tarfile.TarInfo(name)
            if isinstance(value, bytes):
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
            else:
                info.type = value
                info.linkname = '../../outside'
                archive.addfile(info)
    return data.getvalue()


class Response(io.BytesIO):
    def getheader(self, name, default=None):
        return str(len(self.getvalue())) if name == 'Content-Length' else default


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.old = self.home / 'old'
        self.old.mkdir()
        self.out = self.home / 'new space'
        self.data = self.home / 'inputs'
        self.data.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith(('CRDS_', 'STPSF_'))
               and k not in ('PSF_DIR', 'pandeia_refdata')}
        env.update(HOME=str(self.home), CRDS_PATH=str(self.old))
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.before = os.environ.copy()
        self.payload = {}
        self.calls = []
        self.enterContext(patch.object(refs, '_http', side_effect=self.http))
        self.st = refs.PACKAGES['stpsf'][0][-1]
        self.base = refs.SERVER + '/fixture/'
        self.a = 'roman_wfi_flat_0001.asdf'
        self.b = 'roman_wfi_dark_0002.asdf'

    def http(self, url, method, body=None):
        self.calls.append((url, method, body))
        return Response(self.payload[url])

    def tearDown(self):
        self.assertTrue(self.before == dict(os.environ), 'Reference manager mutated process environment')

    def test_no_implicit_apply_or_overwrite(self):
        link = self.home / 'alias'
        link.symlink_to(self.old)
        broken = self.home / 'broken'
        broken.symlink_to(self.out)
        for out in (None, self.old, self.old / 'new', link / 'new', broken, self.home / 'missing/new'):
            with self.assertRaises(ValueError):
                refs.manage('stpsf', out=out, apply=True)
        with self.assertRaises(ValueError):
            refs.manage('crds')
        with self.assertRaises(ValueError):
            refs.manage('crds', self.data, self.data / 'new', True)
        self.assertFalse(self.calls)

    def test_redirect_policy(self):
        for url in ('http://stsci.box.com/a', 'https://stsci.box.com.evil.invalid/a',
                    'https://example.com@stsci.box.com/a', 'https://localhost/a'):
            with self.assertRaises(ValueError):
                refs._check_url(url, True)
        with self.assertRaises(ValueError):
            refs._check_url(self.st, False)

    def test_preview_then_stpsf(self):
        self.payload[self.st] = bundle([('stpsf-data/version.txt', b'2.3.1'),
                                       ('stpsf-data/WFI/filters/x', b'a'), ('stpsf-data/WFI/pupils/x', b'b')])
        plan = refs.manage('stpsf', out=self.out)
        json.dumps(plan)
        self.assertEqual(plan['download_bytes'], len(self.payload[self.st]))
        self.assertEqual(self.calls, [(self.st, 'HEAD', None)])
        self.assertFalse(self.out.exists())
        result = refs.manage('stpsf', out=self.out, apply=True)
        self.assertEqual(result['environment']['STPSF_PATH'], str(self.out / 'stpsf-data'))
        self.assertEqual(result['status'], 'installed')

    def test_unknown_and_blocked(self):
        self.payload[self.st] = b'fixture'
        with patch.object(Response, 'getheader', return_value=None):
            self.assertTrue(refs.manage('stpsf')['download_size_unknown'])
        with patch.object(refs, '_http', side_effect=RuntimeError('HTTP 404')):
            self.assertEqual(refs.manage('stpsf')['status'], 'blocked')
            with self.assertRaisesRegex(RuntimeError, '404'):
                refs.manage('stpsf', out=self.out, apply=True)
        self.assertFalse(self.out.exists())

    def test_tar_safety_and_rollback(self):
        for name, value in [('stpsf-data/../../outside', b'bad'), ('/outside', b'bad'),
                            ('stpsf-data/version.txt', b'2.3'), ('stpsf-data/a', tarfile.SYMTYPE),
                            ('stpsf-data/b', tarfile.LNKTYPE), ('stpsf-data/dev', tarfile.FIFOTYPE)]:
            self.payload[self.st] = bundle([(name, value)])
            with self.assertRaises(RuntimeError):
                refs.manage('stpsf', out=self.out, apply=True)
            self.assertFalse(self.out.exists())
            self.assertFalse((self.home / 'outside').exists())

    def test_pandeia_pair(self):
        data, psf = refs.PACKAGES['pandeia']
        self.payload[data[-1]] = bundle([(data[1] + '/VERSION_DATA', b'2026.1\n'),
                                         (data[1] + '/roman/wfi/config.json', b'{"test":1}')])
        self.payload[psf[-1]] = b'not gzip'
        with self.assertRaises(RuntimeError):
            refs.manage('pandeia', out=self.out, apply=True)
        self.assertFalse(self.out.exists())
        self.payload[psf[-1]] = bundle([(psf[1] + '/VERSION_PSF', b'2026.1'),
                                        (psf[1] + '/roman/wfi/psfs/test.fits', b'fixture')])
        result = refs.manage('pandeia', out=self.out, apply=True)
        self.assertEqual(set(result['environment']), {'pandeia_refdata', 'PSF_DIR'})

    def exposure(self, name, **references):
        # ASDF plugin discovery itself sets CRDS defaults. Keep that fixture-only
        # side effect separate from the environment under test.
        with patch.dict(os.environ):
            import asdf
            with asdf.AsdfFile({'roman': {'meta': {'ref_file': references}}}) as af:
                af.write_to(self.data / name)

    def catalog(self):
        files = {}
        for name in (self.a, self.b, 'roman_wfi_unused_0003.asdf'):
            raw = b'#ASDF fixture ' + name.encode()
            self.payload[self.base + name] = raw
            files[name] = dict(size=len(raw), sha1sum=hashlib.sha1(raw).hexdigest())
        encoded = base64.b64encode(gzip.compress(json.dumps(files).encode())).decode()
        info = dict(reference_url={'unchecked': {'roman': self.base}},
                    download_metadata=dict(crds_encoded='1.0', crds_payload=encoded))
        self.payload[refs.SERVER + '/json/get_server_info/roman-doctor/'] = json.dumps(dict(result=info)).encode()

    def test_scan_dedup_missing_only(self):
        self.catalog()
        self.exposure('one.asdf', flat='crds://' + self.a, dark=self.b, photom='N/A')
        self.exposure('two.ASDF', dark='crds://' + self.b)
        cache = self.old / 'references/roman/wfi'
        cache.mkdir(parents=True)
        (cache / self.a).write_bytes(self.payload[self.base + self.a])
        result = refs.manage('crds', self.data, self.out, True)
        json.dumps(result)
        self.assertEqual(len(result['references'][self.b]), 2)
        self.assertEqual([u for u, method, _ in self.calls if method == 'GET'], [self.base + self.b])
        self.assertEqual(json.loads(self.calls[0][2])['params'], [])
        self.assertEqual((self.out / 'references/roman/wfi' / self.b).read_bytes(), self.payload[self.base + self.b])
        self.assertEqual([f.name for f in cache.iterdir()], [self.a])

    def test_cached_flat_and_unavailable_server(self):
        self.catalog()
        cache = self.old / 'references/roman'
        cache.mkdir(parents=True)
        (cache / self.a).write_bytes(self.payload[self.base + self.a])
        scan = dict(files=[dict(path='sample.asdf', references={'flat': self.a})], errors=[])
        with patch.object(refs.science, 'scan_data', return_value=scan):
            result = refs.manage('crds', self.data, self.out, True)
            self.assertEqual(result['status'], 'already_cached')
            self.assertEqual(result['download_bytes'], 0)
            with patch.object(refs, '_catalog', side_effect=RuntimeError('offline')):
                with self.assertRaisesRegex(RuntimeError, 'offline'):
                    refs.manage('crds', self.data, self.out, True)
        self.assertFalse(self.out.exists())
        self.assertEqual([method for _, method, _ in self.calls], ['POST'])

    def test_checksum_mismatch(self):
        self.catalog()
        self.exposure('one.asdf', flat=self.a)
        self.payload[self.base + self.a] = self.payload[self.base + self.a][:-1] + b'X'
        with self.assertRaisesRegex(RuntimeError, 'checksum'):
            refs.manage('crds', self.data / 'one.asdf', self.out, True)
        self.assertFalse(self.out.exists())

    def test_missing_or_invalid_metadata(self):
        self.exposure('bad.asdf', dark='crds://../bad.asdf')
        (self.data / 'invalid.asdf').write_bytes(b'not ASDF')
        result = refs.manage('crds', self.data)
        self.assertEqual(result['status'], 'blocked')
        self.assertGreaterEqual(len(result['errors']), 2)
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()
