import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import roman_doctor as doctor
import roman_doctor_install as installer


class InstallTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(installer.requests(['roman_datamodels','stcal==1.0'],doctor.PACKAGES),{'roman-datamodels':None,'stcal':'1.0'})
        for items in (['sneaky'],['stcal==1.0rc2'],['romancal','RomanCal'],['rad @ https://example.com'],['crds>=1']):
            with self.assertRaises(ValueError):
                installer.requests(items,doctor.PACKAGES)

    def test_invalid_args(self):
        with contextlib.redirect_stderr(io.StringIO()), patch.object(installer,'manage',side_effect=AssertionError):
            for args in ('--install rad --apply','--install rad --apply --current --out DIR','--install rad --test','--install-data stpsf --current','--install-data crds','--install-data pandeia --apply','--install rad --update','--install-data crds --data . --install rad'):
                with self.assertRaises(SystemExit):
                    doctor.main(args.split())

    def test_existing(self):
        with patch.object(installer,'snapshot',return_value={'packages':{'stcal':'1.21.0'}}),patch.object(installer,'resolve',side_effect=AssertionError):
            self.assertEqual(installer.manage(['stcal'],doctor.PACKAGES)['status'],'no-op')
            with self.assertRaises(ValueError):
                installer.manage(['stcal==1.22.1'],doctor.PACKAGES)

    def test_preview(self):
        with tempfile.TemporaryDirectory() as root, patch.object(installer,'snapshot',return_value={'packages':{}}), patch.object(installer,'call'), patch.object(installer,'resolve',return_value={'rad':{'version':'1.0'}}), patch.object(installer,'install',side_effect=AssertionError):
            target=Path(root)/'new'
            report=installer.manage(['rad'],doctor.PACKAGES,out=target)
            self.assertFalse(target.exists())
            self.assertFalse(report['applied'])
            with self.assertRaises(ValueError):
                installer.manage(['rad'],doctor.PACKAGES,out=Path(root),apply=True)

    def test_wheel_policy(self):
        row={'metadata':{'name':'rad','version':'1.2.1'},'download_info':{'url':'https://files.pythonhosted.org/packages/rad-1.2.1-py3-none-any.whl','archive_info':{'hashes':{'sha256':'a'*64}}}}
        self.assertIn('rad',installer.validate([row],{}, {'rad':'1.2.1'}))
        for before,wanted in (({'rad':'1.0'},{'rad':None}),({},{'rad':'1.0'})):
            with self.assertRaises(ValueError):
                installer.validate([row],before,wanted)
        row['download_info']['url']='https://example.com/rad-1.2.1-py3-none-any.whl'
        with self.assertRaises(ValueError):
            installer.validate([row],{},{'rad':None})
