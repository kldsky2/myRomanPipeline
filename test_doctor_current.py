import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import roman_doctor_current as current


class CurrentTests(unittest.TestCase):
    def test_pins(self):
        with patch.object(current, '_active', side_effect=AssertionError):
            for pins in ([], 'rad==1', ['rad'], ['pip==25'], ['rad==1rc2'], ['rad==1+local'],
                         ['stcal>=1'], ['stcal==2', 'STCAL==3'], ['stcal==1.*']):
                with self.subTest(pins=pins), self.assertRaises(ValueError):
                    current.update_current(pins)

    def test_inactive_and_base(self):
        with patch.dict(os.environ, {'CONDA_PREFIX': sys.prefix, 'CONDA_DEFAULT_ENV': 'base'}, clear=True):
            with self.assertRaises(ValueError):
                current._active()

    def test_existing_upgrade_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            before = dict(prefix=tmp, packages={'rad': '2'})
            for wanted in ({'rad': '1'}, {'rad': '2.0'}, {'stcal': '3'}):
                with self.assertRaises(ValueError):
                    current._inventory(None, root, wanted, before)
            (root/'conda-meta').mkdir()
            (root/'conda-meta/rad-2-0.json').write_text(json.dumps({'name': 'rad'}))
            with self.assertRaisesRegex(ValueError, 'conda'):
                current._inventory(None, root, {'rad': '3'}, before)

    def test_dependency_graph(self):
        installed = {'rad': ('1', ['old'], []), 'consumer': ('1', ['rad<2'], [])}
        meta = dict(name='rad', version='2')
        rows = [{'metadata': meta}]
        with self.assertRaisesRegex(ValueError, 'consumer'):
            current._dependencies(installed, rows)
        rows.append({'metadata': dict(name='consumer', version='2', requires_dist=['rad>=2'])})
        current._dependencies(installed, rows)
        for dep in ('missing', 'consumer<2', 'consumer[test]', 'consumer @ https://example.org/a'):
            meta['requires_dist'] = [dep]
            with self.assertRaises(ValueError):
                current._dependencies(installed, rows)
        meta.update(requires_dist=['missing; extra == "test"'], requires_python='>=99')
        with self.assertRaisesRegex(ValueError, 'Python'):
            current._dependencies(installed, rows)
        meta['requires_python'] = '>=3'
        current._dependencies(installed, rows)

    @unittest.skipUnless(os.environ.get('RNSIMPLE_LIVE') == '1', 'temporary venv only; requires PyPI')
    def test_live_idna(self):
        home = Path.home().resolve()
        self.assertEqual(home.parent, Path(tempfile.gettempdir()).resolve())
        self.assertTrue(home.name.startswith('rnsimple.'))
        self.assertNotEqual(sys.prefix, sys.base_prefix)
        self.assertEqual(Path(sys.prefix).resolve(), home/'v')
        with patch.object(current.doctor, 'PACKAGES', ['idna']):
            result = current.update_current(['idna==3.10'])
        self.assertTrue(result['applied'])
        self.assertEqual(result['previous'], {'idna': '3.7'})
        log = Path(result['log'])
        self.assertEqual(json.loads(log.read_text()), result)
        self.assertIn('idna==3.10 --hash=sha256:', (log.parent/'install.lock').read_text())
        self.assertEqual(json.loads((log.parent/'after.json').read_text())['packages']['idna'], '3.10')
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    unittest.main()
