"""Offline tests: fake S3 and ASDF, real in-memory fsspec when available."""
import io
import json
import sys
import unittest
from unittest.mock import MagicMock, patch

import roman_cloud as cloud


class CloudTests(unittest.TestCase):
    def setUp(self):
        name = 'r0108909002001002027_0001_wfi05_f106_cal.asdf'
        self.product = dict(name=name, uri='mast:ROMAN/product/' + name, level='2',
                            kind='cal', access='PUBLIC', size=8 * cloud._BLOCK)
        self.uri = 's3://stpubdata/roman/public/1089/L2/' + name
        self.asdf = MagicMock()
        self.sdk = MagicMock()
        self.s3 = self.sdk.client.return_value
        self.s3.head_object.return_value = dict(ContentLength=self.product['size'], ETag='tag')
        self.s3.get_object.side_effect = self.response
        modules = dict(asdf=self.asdf, boto3=self.sdk, botocore=MagicMock())
        modules['botocore.config'] = MagicMock()
        self.config = modules['botocore.config'].Config
        try:
            import fsspec.caching
        except ImportError:
            self.has_cache = False
        else:
            self.has_cache = True
        self.enterContext(patch.dict(sys.modules, modules))

    def response(self, **request):
        start, end = map(int, request['Range'][6:].split('-'))
        count = end - start + 1
        self.assertEqual(request['IfMatch'], 'tag')
        self.assertLessEqual(count, cloud._BLOCK)
        return dict(Body=io.BytesIO(b'x' * count), ResponseMetadata={'HTTPStatusCode': 206},
                    ContentLength=count, ContentRange=f"bytes {start}-{end}/{self.product['size']}",
                    ETag='tag')

    def test_ref(self):
        ref = cloud.cloud_ref(dict(self.product, extra='secret', cloud_uri=self.uri))
        self.assertEqual(ref['s3_uri'], self.uri)
        self.assertNotIn('secret', json.dumps(ref))
        self.assertEqual(cloud.cloud_ref(json.loads(json.dumps(ref))), ref)
        name = 'r01089_p_v12345678901234_123m45x1y2_f158_coadd.asdf'
        ref = cloud.cloud_ref(dict(self.product, name=name, uri='mast:ROMAN/product/' + name,
                                   kind='coadd', level='3'))
        self.assertEqual(ref['s3_uri'], 's3://stpubdata/roman/public/1089/L3/' + name)
        self.sdk.client.assert_not_called()

    def test_reject_before_open(self):
        for change in [dict(access='PRIVATE'), dict(uri='wrong'), dict(size=None), dict(size=5),
                       dict(level='1'), dict(kind='cat'), dict(s3_uri=self.uri + '?token=secret'),
                       dict(cloud_uri=self.uri.replace('1089/', '../')), dict(s3_uri='s3://other/key')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                with cloud.open_cloud(dict(self.product, **change)):
                    self.fail()
        self.sdk.client.assert_not_called()

    def require_cache(self):
        if not self.has_cache:
            self.skipTest('fsspec not installed')

    def test_lazy_ranges(self):
        self.require_cache()
        with cloud.open_cloud(self.product) as af:
            self.assertIs(af, self.asdf.open.return_value.__enter__.return_value)
            stream = self.asdf.open.call_args.args[0]
            self.asdf.open.assert_called_once_with(stream, mode='r', lazy_load=True, memmap=False)
            self.s3.get_object.assert_not_called()
            self.assertFalse(stream.writable())
            with self.assertRaises(OSError):
                stream.read()
            self.assertEqual(stream.read(4), b'xxxx')
            stream.seek(0)
            self.assertEqual(stream.read(4), b'xxxx')
            self.assertEqual(self.s3.get_object.call_count, 1)
            stream.seek(-3, 2)
            self.assertEqual(stream.read(-1), b'xxx')
            self.assertEqual(self.s3.get_object.call_count, 2)
            self.assertIs(self.config.call_args.kwargs['signature_version'], sys.modules['botocore'].UNSIGNED)
        self.assertTrue(stream.closed)
        self.s3.close.assert_called_once()
        self.asdf.open.return_value.__exit__.assert_called_once()

    def test_budget(self):
        self.require_cache()
        with cloud.open_cloud(self.product):
            stream = self.asdf.open.call_args.args[0]
            for _ in range(7):
                stream.read(cloud._BLOCK - 1)
            with self.assertRaises(OSError):
                stream.seek(-1, 2)
                stream.read(1)
            self.assertEqual(self.s3.get_object.call_count, 7)

    def test_bad_range(self):
        self.require_cache()
        body = MagicMock()
        self.s3.get_object.side_effect = None
        self.s3.get_object.return_value = dict(Body=body, ResponseMetadata={'HTTPStatusCode': 200})
        with self.assertRaises(OSError), cloud.open_cloud(self.product):
            self.asdf.open.call_args.args[0].read(1)
        body.read.assert_not_called()
        body.close.assert_called_once()
        self.s3.close.assert_called_once()

    def test_mismatch(self):
        self.require_cache()
        self.s3.head_object.return_value['ContentLength'] += 1
        with self.assertRaises(OSError), cloud.open_cloud(self.product):
            self.fail()
        self.s3.get_object.assert_not_called()
        self.asdf.open.assert_not_called()
        self.s3.close.assert_called_once()

    def test_missing_dependency(self):
        with patch.dict(sys.modules, asdf=None), self.assertRaises(RuntimeError):
            with cloud.open_cloud(self.product):
                self.fail()
        self.sdk.client.assert_not_called()


if __name__ == '__main__':
    unittest.main()
