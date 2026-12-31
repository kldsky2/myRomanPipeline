"""Bounded PID inventory queries. Only the coordinator writes checkpoints."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from hashlib import sha256
import json
import os
import re
import sys
import tempfile
import time

if __package__:
    from . import roman_coord as coord
else:
    import roman_coord as coord


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode()).hexdigest()


def request_batch(batch):
    with coord.public_session() as session:
        session.audit = []
        rows, errors = coord.fetch_products(session, batch)
        return rows, errors, session.audit


class Inventory:
    def __init__(self, save, workers=4, quiet=False, source='both'):
        coord.check(source in ('both', 'wfi', 'caom'), 'Invalid inventory source')
        self.source = source
        suffix = '.products' if source == 'both' else '.products.' + source
        self.root = save.with_name('.' + save.name + suffix) if save else None
        self.workers = workers
        self.quiet = quiet

    def show(self, text):
        if not self.quiet:
            print(text, file=sys.stderr, flush=True)

    def index(self, label, stats):
        if not stats['pages']:
            self.index_start = time.monotonic()
        rows = stats['rows']
        eta = 'pending'
        if rows:
            eta = f"{(time.monotonic()-self.index_start)*(stats['expected']-rows)/rows:.1f}s"
        self.show(f"Index {label}: page {stats['pages']} rows {stats['rows']}/"
                  f"{stats.get('expected', '?')} ETA {eta}")

    def read(self, path, batch):
        if not path or not path.is_file() or path.is_symlink():
            return None
        try:
            doc = json.loads(path.read_bytes())
            item = doc['payload']
            if (doc['sha256'] == digest(item) and item['index'] == self.identity
                    and item['batch'] == batch and isinstance(item['audit'], list)
                    and all(isinstance(a, dict) for a in item['audit'])
                    and self.valid(batch, item['rows'])):
                return item['rows'], [], [dict(a, resumed=True) for a in item['audit']]
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            pass
        self.show(f'Ignoring stale or invalid batch: {path.name}')
        return None

    def valid(self, batch, rows):
        probe = dict(parents={k: self.parents[k] for k in batch}, files=[], gaps=[])
        coord.merge_products(probe, [(rows, [])])
        if probe['gaps']:
            return False
        # Never persist a batch that the final manifest reader would reject.
        if __package__:
            from . import roman_archive as archive
        else:
            import roman_archive as archive
        try:
            archive.load(archive.freeze(dict(probe, schema=1)))
        except (TypeError, ValueError):
            return False
        return True

    def write(self, path, batch, rows, audit):
        # Do not persist arbitrary server fields or signed URLs.
        keys = 'dataset access filename jdaviz_uri size category file_suffix type filters calibration_software_version'.split()
        item = dict(index=self.identity, batch=batch, audit=audit,
                    rows=[{k: row[k] for k in keys if k in row} for row in rows])
        raw = json.dumps(dict(payload=item, sha256=digest(item)))
        if re.search(r'(?i)(signature=|x-amz-|[?&]token=|https?://[^" ]+\?)', raw):
            return
        with tempfile.NamedTemporaryFile(dir=self.root, prefix='.batch-tmp-', delete=False, mode='w') as f:
            try:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(f.name, path)
            finally:
                if os.path.exists(f.name):
                    os.unlink(f.name)

    def prepare(self):
        coord.check(not self.root.is_symlink(), 'Unsafe product checkpoint directory')
        marker = self.root / '.roman-inventory-v1'
        if not self.root.exists():
            self.root.mkdir(mode=0o700, parents=True)
            marker.touch(exist_ok=False)
        coord.check(marker.is_file() and not marker.is_symlink(), 'Unrecognized checkpoint directory')

    def cleanup(self):
        if self.root and self.root.is_dir() and not self.root.is_symlink():
            marker = self.root / '.roman-inventory-v1'
            for path in self.root.iterdir():
                if (re.fullmatch(r'batch-\d{8}\.json|\.batch-tmp-[a-z0-9_]{8}', path.name)
                        and path.is_file() and not path.is_symlink()):
                    path.unlink()
            if set(self.root.iterdir()) == {marker}:
                marker.unlink()
                self.root.rmdir()

    def __call__(self, m, batches):
        self.parents = m['parents']
        coord.check(m.get('source', 'both') == self.source, 'Checkpoint source mismatch')
        identity = [1, m['endpoints'], m['pids'], self.parents]
        # Preserve the exact v1 digest and directory for old two-index runs.
        self.identity = digest(identity if self.source == 'both' else identity + [self.source])
        if self.root and batches:
            self.prepare()
        total = len(batches)
        results = [None] * total
        pending = {}
        start = time.monotonic()
        cursor = done = reused = failed = 0

        def progress():
            elapsed = time.monotonic() - start
            fresh = done - reused
            eta = f'{elapsed*(total-done)/fresh:.1f}s' if fresh else ('0s' if done == total else 'pending')
            self.show(f'Products {done}/{total} batches | workers {self.workers} | resumed {reused} | '
                      f'failed {failed} | elapsed {elapsed:.1f}s | ETA {eta}')

        progress()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while cursor < total or pending:
                while cursor < total and len(pending) < self.workers:
                    i = cursor
                    cursor += 1
                    path = self.root / f'batch-{i:08d}.json' if self.root else None
                    cached = self.read(path, batches[i])
                    if cached is not None:
                        results[i] = cached
                        done += 1
                        reused += 1
                        progress()
                    else:
                        if path and path.is_file() and not path.is_symlink():
                            path.unlink()
                        pending[pool.submit(request_batch, batches[i])] = i, path
                if not pending:
                    break
                ready, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                for future in ready:
                    i, path = pending.pop(future)
                    rows, errors, audit = results[i] = future.result()
                    if errors or not self.valid(batches[i], rows):
                        failed += 1
                    elif path:
                        self.write(path, batches[i], rows, audit)
                    done += 1
                progress()
        # Completion order must not determine audit order, conflicts, or IDs.
        # A URI disagreement across batches is invisible to local validation.
        # Invalidate all contributors so a retry can resolve the conflict.
        if self.root:
            seen, bad = {}, set()
            for i, (rows, _, _) in enumerate(results):
                for row in rows:
                    name = row.get('filename')
                    if not isinstance(name, str):
                        continue
                    level = str(row.get('category'))
                    kind = str(row.get('file_suffix') or row.get('type') or level).lstrip('_').lower()
                    meta = name, row.get('jdaviz_uri'), level, kind, row.get('size'), row.get('access')
                    previous, j = seen.setdefault(name.lower(), (meta, i))
                    if previous != meta:
                        bad.update((i, j))
            for i in bad:
                (self.root / f'batch-{i:08d}.json').unlink(missing_ok=True)
        for rows, errors, audit in results:
            m['requests'].extend(audit)
            yield rows, errors
