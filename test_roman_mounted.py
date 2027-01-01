import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class Mounted(unittest.TestCase):
    def test_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            public = base / 'public'
            for level in ['L2', 'L4']:
                (public / '1098' / level).mkdir(parents=True)
            for detector in ['01', '02']:
                stem = 'r0109803001001001001_0400_wfi' + detector + '_f129_'
                (public / '1098/L2' / (stem + 'cal.asdf')).touch()
                (public / '1098/L4' / (stem + 'cat.parquet')).touch()
            (public / '1054').symlink_to(public / '1098', target_is_directory=True)
            cmd = [sys.executable, '-B', str(Path(__file__).resolve().with_name('roman.py')),
                   'archive', '--mounted', '--from', str(public)]

            def query(*args):
                return subprocess.run(cmd + list(args), cwd=tmp, capture_output=True, text=True, timeout=30)

            self.assertIn('PID directories (1): 1098', query().stdout)
            result = query('--pid', '1098', '--level', '2', '4', '--out', 'report')
            self.assertEqual(result.returncode, 0, result.stderr)
            with (base / 'report/programs.csv').open() as stream:
                row = next(csv.DictReader(stream))
                self.assertEqual((row['files'], row['exposures']), ('4', '1'))
            result = query('--pid', '1098', '--kind', 'cal', '--detector', 'WFI01', '--verbose')
            self.assertEqual(result.stdout.count('cal.asdf'), 1)
            self.assertNotIn('parquet', result.stdout)
            for args in [('--pid', '1054'), ('--pid', '9999'), ('--download',), ('--out', 'report')]:
                self.assertNotEqual(query(*args).returncode, 0)
