"""Offline by default. Set ROMAN_TEST_PYPI=1 to also check public stcal metadata."""
import os
import unittest
from importlib.metadata import version
from unittest.mock import patch

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from roman_doctor_candidates import candidates


BASE = 'https://pypi.org/pypi/demo-pkg'


def wheel(v, tag='py3-none-any', **changes):
    file = dict(filename=f'demo_pkg-{v}-{tag}.whl', packagetype='bdist_wheel',
                yanked=False, upload_time_iso_8601='2026-09-03T12:00:00Z')
    file.update(changes)
    return file


def release(v, **changes):
    info = dict(name='Demo_Pkg', version=v, requires_dist=['other>=1'], requires_python='>=3')
    info.update(changes)
    return dict(info=info, urls=[wheel(v)])


class DoctorCandidates(unittest.TestCase):
    @patch('roman_doctor.fetch')
    def test_range_and_wheels(self, fetch):
        files = {v: [wheel(v)] for v in ('1', '1.9', '1.10', '1.11', '1.10rc1', '1.5.dev1',
                                         '1.8+local', 'bad', '1.8.post1')}
        files.update({'1.1': [wheel('1.1', yanked=True)], '1.2': [wheel('1.2', 'py3-none-fakeos')],
                      '1.3': [wheel('1.3', requires_python='>=99')], '1.4': [dict(packagetype='sdist')],
                      '1.5': [wheel('1.6')], '1.6': [wheel('1.6', filename='wrong-1.6-py3-none-any.whl')],
                      '1.7': [wheel('1.7', filename='broken.whl')]})
        files['1.9'].insert(0, wheel('1.9', yanked=True))
        docs = {BASE + '/json': dict(releases=files)}
        for v in ('1.9', '1.10', '1.8.post1'):
            docs[f'{BASE}/{v}/json'] = release(v)
        fetch.side_effect = docs.__getitem__
        rows, errors = candidates('Demo_Pkg', '1', '1.10')
        self.assertEqual(errors, [])
        self.assertEqual([r['latest'] for r in rows], ['1.10', '1.9', '1.8.post1'])
        self.assertEqual(rows[0], dict(latest='1.10', requires=['other>=1'],
                                      requires_python='>=3', uploaded='2026-09-03'))
        self.assertEqual(fetch.call_count, 4)

    @patch('roman_doctor.fetch')
    def test_recheck_and_continue(self, fetch):
        index = dict(releases={v: [wheel(v)] for v in '234567'})
        withdrawn = release('4')
        withdrawn['urls'][0]['yanked'] = True
        fetch.side_effect = [index, TimeoutError('offline'), release('6', name='other'),
                             release('5', requires_python='>=99'), withdrawn,
                             release('3', yanked=True), release('2', requires_dist=None)]
        rows, errors = candidates('demo-pkg', '1', '7')
        self.assertEqual([r['latest'] for r in rows], ['2'])
        self.assertEqual(rows[0]['requires'], [])
        self.assertEqual(len(errors), 2)
        self.assertIn('demo-pkg==7', errors[0])
        self.assertIn('demo-pkg==6', errors[1])

    @patch('roman_doctor.fetch', side_effect=OSError('offline'))
    def test_empty_and_network_failure(self, fetch):
        self.assertEqual(candidates('demo-pkg', '1', '1'), ([], []))
        fetch.assert_not_called()
        rows, errors = candidates('demo-pkg', '1', '2')
        self.assertFalse(rows)
        self.assertIn('offline', errors[0])

    @unittest.skipUnless(os.getenv('ROMAN_TEST_PYPI') == '1', 'public PyPI opt-in')
    def test_stcal_pypi(self):
        rows, errors = candidates('stcal', '1.21.0', '1.22.1')
        print('Local stcal:', version('stcal'), 'drizzle:', version('drizzle'))
        self.assertEqual(errors, [])
        self.assertTrue(rows)
        for row in rows:
            deps = [s for s in row['requires'] if canonicalize_name(Requirement(s).name) == 'drizzle']
            print(row['latest'], row['uploaded'], row['requires_python'], deps)
            self.assertTrue(deps)


if __name__ == '__main__':
    unittest.main()
