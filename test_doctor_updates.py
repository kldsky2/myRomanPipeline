import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import roman_doctor as d
import roman_doctor_science as s


class DoctorUpdates(unittest.TestCase):
    def test_offline(self):
        with patch.object(d,'fetch',side_effect=AssertionError), patch.object(s,'online_context',side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(d.main(['--json']),0)
            data=json.loads(buf.getvalue())
            self.assertFalse(data['network_tested'])
            self.assertTrue(set(d.PACKAGES)<=set(data['packages']))

    def test_guard(self):
        with contextlib.redirect_stderr(io.StringIO()), patch.object(d,'apply',side_effect=AssertionError):
            for args in [['--apply'],['--update','--apply','--out','NEW'],['--update','stcal','--apply','--out','.'],['--update','other'],['--update','stcal','--app']]:
                with self.assertRaises(SystemExit):
                    d.main(args)

    def test_plan(self):
        self.assertFalse(d.plan(['stcal'],{'stcal':'1.21.0'},{'stcal':{'latest':'1.9.0'}}))
        with self.assertRaises(ValueError):
            d.plan(['corgidrp'],{'corgidrp':None},{'corgidrp':{'latest':'5'}})

    def test_conflict_no_write(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(d,'release',return_value={'latest':'999.1','tag':'999.1','requires':['python-missing-doctor-dep==3']}), patch.object(d,'version',return_value='1.0'):
            dest=Path(tmp)/'new'
            with self.assertRaisesRegex(ValueError,'依赖冲突'):
                d.main(['--update','stcal','--apply','--out',str(dest)])
            self.assertFalse(dest.exists())

    def test_context_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(s,'online_context',side_effect=OSError):
            dest=Path(tmp)/'new'
            with self.assertRaisesRegex(ValueError,'Context'):
                d.main(['--update','context','--apply','--out',str(dest)])
            self.assertFalse(dest.exists())

    def test_preview(self):
        with patch.object(s,'online_context',return_value='roman_9999.pmap'), patch.object(d,'apply',side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()) as out:
            d.main(['--update','context','--json'])
            self.assertFalse(json.loads(out.getvalue())['preview']['applied'])
