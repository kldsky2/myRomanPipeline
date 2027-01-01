"""Anonymous, range-only reads of trusted, self-contained public Roman ASDF.

Only roman_archive.public_key L2 cal / L3 coadd layouts. An optional s3_uri
or cloud_uri must match that exact key. No MAST resolution, signed URLs,
external ASDF references, staging or download fallback. A reference identifies
an object path, not an immutable version or proof of availability. Use lazy
arrays inside the context; accessing one may fetch a whole ASDF array block.
Tiny objects and reads exhausting the per-open transfer budget fail closed.
"""
import io
from contextlib import closing, contextmanager

if __package__:
    from . import roman_archive as archive
else:
    import roman_archive as archive


_BLOCK = 256 * 1024
_BUCKET = 'stpubdata'


def cloud_ref(product):
    """Return offline JSON-safe identity fields, never arbitrary manifest extras."""
    if not isinstance(product, dict) or not all(isinstance(product.get(k), str)
                                              for k in ('name', 'level', 'kind')):
        raise ValueError('Expected a Roman manifest product')
    key = archive.public_key(product)
    if not key or not key.endswith('.asdf'):
        raise ValueError('Expected a known-size public Roman L2 cal or L3 coadd ASDF')
    uri = f's3://{_BUCKET}/{key}'
    for field in ('s3_uri', 'cloud_uri'):
        if field in product and product[field] != uri:
            raise ValueError('Cloud URI does not match the canonical public key')
    return dict(name=product['name'], uri=product['uri'], size=product['size'],
                level=product['level'], kind=product['kind'], access='PUBLIC', s3_uri=uri)


class _Reader(io.BufferedIOBase):
    """Seekable input; check S3 response headers before consuming any body."""
    def __init__(self, client, ref, cache_type):
        self._client = client
        self._obj = dict(Bucket=_BUCKET, Key=ref['s3_uri'].split('/', 3)[3])
        self._size = ref['size']
        self._pos = self._spent = 0
        head = client.head_object(**self._obj)
        if head.get('ContentLength') != self._size or not head.get('ETag'):
            raise OSError('S3 size mismatch or missing ETag')
        self._tag = head['ETag']
        self._cache = cache_type(_BLOCK, self._fetch, self._size, maxblocks=32)

    def _fetch(self, start, stop):
        stop = min(stop, self._size)
        if start >= stop:
            return b''
        count = stop - start
        if start < 0 or count > _BLOCK or self._spent + count >= self._size:
            raise OSError('Refusing whole-object transfer')
        self._spent += count
        response = self._client.get_object(**self._obj, IfMatch=self._tag,
                                           Range=f'bytes={start}-{stop-1}')
        with closing(response['Body']) as body:
            if (response['ResponseMetadata']['HTTPStatusCode'] != 206 or
                    response.get('ContentRange') != f'bytes {start}-{stop-1}/{self._size}' or
                    response.get('ContentLength') != count or response.get('ETag') != self._tag):
                raise OSError('Unverified S3 range response')
            data = body.read(count)
            if len(data) != count:
                raise OSError('Short S3 range response')
            return data

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self._pos

    def seek(self, offset, whence=0):
        self._checkClosed()
        if whence not in (0, 1, 2):
            raise ValueError('Invalid whence')
        pos = (0, self._pos, self._size)[whence] + offset
        if pos < 0:
            raise ValueError('Negative offset')
        self._pos = pos
        return pos

    def read(self, size=-1):
        self._checkClosed()
        # ASDF reads its trailing YAML block index with read(-1).
        if size is None or size < 0:
            size = max(0, self._size - self._pos)
            if size > _BLOCK:
                raise OSError('Unbounded read outside the ASDF index')
        if size >= self._size:
            raise OSError('Only bounded partial reads are supported')
        if not size or self._pos >= self._size:
            return b''
        data = self._cache._fetch(self._pos, min(self._pos + size, self._size))
        self._pos += len(data)
        return data

    def readinto(self, buffer):
        view = memoryview(buffer).cast('B')
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)

    def close(self):
        self._cache = None
        super().close()


@contextmanager
def open_cloud(product):
    """Yield an asdf.AsdfFile; requires asdf, boto3 and fsspec in one environment."""
    ref = cloud_ref(product)
    if ref['size'] <= _BLOCK:
        raise ValueError('Object too small for partial block access')
    try:
        import asdf
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        from fsspec.caching import BlockCache
    except ImportError as exc:
        raise RuntimeError('Cloud reads require asdf, boto3 and fsspec') from exc

    config = Config(signature_version=UNSIGNED, ignore_configured_endpoint_urls=True)
    with closing(boto3.client('s3', region_name='us-east-1', config=config)) as client:
        with _Reader(client, ref, BlockCache) as stream:
            with asdf.open(stream, mode='r', lazy_load=True, memmap=False) as af:
                yield af
