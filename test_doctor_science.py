"""Offline engineering fixtures only; never invoke a CRDS sync."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import roman_doctor_science as science


class ScienceDoctor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.root = self.folder / 'old'
        env = {k: v for k, v in os.environ.items() if not k.startswith('CRDS_')}
        env.update(CRDS_PATH=str(self.root), STPSF_PATH=str(self.folder / 'missing'))
        guard = patch.dict(os.environ, env, clear=True)
        guard.start()
        self.addCleanup(guard.stop)
        self.maps = self.root / 'mappings/roman'
        self.cfg = self.root / 'config/roman'
        self.refs = self.root / 'references/roman/wfi'
        for directory in (self.maps, self.cfg, self.refs):
            directory.mkdir(parents=True)
        self.context = 'roman_0002.pmap'

    def test_context_precedence(self):
        (self.maps / 'roman_9999.pmap').touch()
        self.assertIsNone(science.local_crds()['effective_context'])
        (self.cfg / 'server_config').write_text(repr(dict(latest_context=self.context,
                                                         operational_context='roman_0001.pmap')))
        report = science.local_crds()
        self.assertEqual(report['cached_context'], self.context)
        self.assertEqual(report['effective_context'], self.context)
        self.assertFalse(report['context_present'])
        self.assertIsNone(report['deep'])
        for explicit, expected in [('roman-latest', self.context), ('roman_9999.pmap', 'roman_9999.pmap'),
                                   ('roman-build', None), ('jwst_1234.pmap', None)]:
            os.environ['CRDS_CONTEXT'] = explicit
            self.assertEqual(science.local_crds()['effective_context'], expected)

    def test_overrides(self):
        os.environ.update(CRDS_PATH_SINGLE=str(self.root), CRDS_MAPPATH='/ignored',
                          CRDS_MAPPATH_SINGLE=str(self.maps), CRDS_CFGPATH=str(self.cfg.parent))
        report = science.local_crds()
        self.assertEqual(report['mappings'], str(self.maps))
        self.assertEqual(report['config'], str(self.cfg))
        self.assertEqual(report['references'], str(self.root / 'references'))

    def test_selector_tree_and_partials(self):
        os.environ['CRDS_CONTEXT'] = self.context
        (self.maps / self.context).write_text("header={'derived_from':'roman_0001.pmap'}\n"
                                            "selector={'WFI':'roman_wfi_0002.imap'}")
        (self.maps / 'roman_wfi_0002.imap').write_text(
            "selector={'FLAT':'flat.rmap','DARK':'dark.rmap','OTHER':'N/A'}")
        (self.maps / 'flat.rmap').write_text(
            "selector=Match({('A',):UseAfter({'1':'roman_wfi_a.asdf','2':'roman_wfi_b.asdf'})})")
        (self.refs / 'roman_wfi_a.asdf').write_bytes(b'fixture')
        (self.refs / 'roman_wfi_b.asdf').touch()
        for name in ('.tmp_roman_wfi_b.asdf_123', 'x.part'):
            (self.refs / name).touch()
        report = science.local_crds(True)
        json.dumps(report)
        deep = report['deep']
        self.assertEqual(len(deep['partial_files']), 2)
        self.assertGreater(deep['cache_bytes'], 0)
        self.assertIsInstance(deep['free_bytes'], int)
        tree, = deep['contexts']
        self.assertEqual(tree['missing_mappings'], ['dark.rmap'])
        self.assertEqual(tree['missing_references'], ['roman_wfi_b.asdf'])
        self.assertEqual(tree['reference_count'], 2)
        self.assertFalse((self.cfg / 'ref_cache_subdir_mode').exists())

    def test_invalid_metadata_and_selector_are_not_executed(self):
        marker = self.folder / 'marker'
        expression = f"__import__('pathlib').Path({str(marker)!r}).touch()"
        (self.cfg / 'server_config').write_text(expression)
        (self.maps / self.context).write_text('selector=' + expression)
        report = science.local_crds(True)
        self.assertTrue(report['errors'])
        self.assertTrue(report['deep']['contexts'][0]['errors'])
        self.assertFalse(marker.exists())

    def test_scan(self):
        import asdf
        meta = dict(calibration_software_version='test', instrument=dict(detector='WFI01', optical_element='F158'),
                    exposure=dict(start_time='2026-01-01'), cal_step=dict(dark='COMPLETE'),
                    ref_file=dict(crds=dict(context=self.context, version='fixture'), dark='crds://dark.asdf'))
        for file in (self.root / 'one.asdf', self.maps / 'two.ASDF'):
            with asdf.AsdfFile({'roman': {'meta': meta}}) as af:
                af.write_to(file)
        before = file.stat().st_mtime_ns
        (self.root / 'bad.asdf').write_bytes(b'broken')
        (self.root / 'ignored.asdf.part').touch()
        (self.root / 'link.asdf').symlink_to(file)
        report = science.scan_data(self.root)
        self.assertEqual(file.stat().st_mtime_ns, before)
        self.assertEqual(len(report['files']), 3)
        self.assertEqual(report['groups'][0]['count'], 2)
        self.assertEqual(sum(bool(row['error']) for row in report['files']), 1)
        row = next(r for r in report['files'] if not r['error'])
        self.assertEqual((row['date'], row['sca'], row['filter']), ('2026-01-01', 'WFI01', 'F158'))
        self.assertEqual(row['steps'], {'dark': 'COMPLETE'})
        self.assertEqual(row['references'], {'dark': 'crds://dark.asdf'})
        self.assertEqual(row['context'], self.context)

    def test_smoke_isolation(self):
        before = dict(os.environ)
        result = science.smoke()
        self.assertEqual(result['asdf']['status'], 'pass')
        self.assertEqual(result['crds']['status'], 'untested')
        self.assertEqual(result['stpsf']['status'], 'missing')
        self.assertEqual(before, dict(os.environ))
        self.assertFalse((self.folder / 'missing').exists())

    def test_production_only(self):
        from crds.client.proxy import crds_encode
        encoded = io.BytesIO(json.dumps(dict(result=crds_encode(self.context), error=None)).encode())
        with patch.object(science.request, 'urlopen', return_value=encoded):
            self.assertEqual(science.online_context(), self.context)
        os.environ.update(CRDS_SERVER_URL='https://invalid.example', CRDS_CONTEXT='roman_9999.pmap')
        for value in (self.context, 'jwst_0001.pmap', '../roman_0001.pmap', None):
            response = io.BytesIO(json.dumps(dict(result=value, error=None)).encode())
            with patch.object(science.request, 'urlopen', return_value=response) as call:
                if value == self.context:
                    self.assertEqual(science.online_context(), value)
                else:
                    with self.assertRaises(ValueError):
                        science.online_context()
                url, body = call.call_args.args
                self.assertTrue(url.startswith('https://roman-crds.stsci.edu/json/'))
                self.assertEqual(json.loads(body)['params'], ['roman', 'latest'])
        with patch.object(science.request, 'urlopen', side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                science.online_context()

    def test_sync_plan_only(self):
        dest = self.folder / 'new'
        os.environ.update(CRDS_PATH_SINGLE=str(self.root), CRDS_CONTEXT='roman_9999.pmap',
                          CRDS_MAPPATH_SINGLE=str(self.maps), CRDS_CFGPATH=str(self.cfg),
                          CRDS_DOWNLOAD_PLUGIN='never', CRDS_REFPATH=str(self.refs))
        before = dict(os.environ)
        with patch.object(science.subprocess, 'run', side_effect=AssertionError):
            cmd, env = science.sync_command(self.context, dest)
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[cmd.index('-m'):], ['-m', 'crds.sync', '--roman', '--contexts', self.context])
        self.assertEqual(env['CRDS_PATH'], str(dest.resolve()))
        self.assertEqual(env['CRDS_SERVER_URL'], science.SERVER)
        self.assertFalse(any(k.startswith('CRDS_') and k != 'CRDS_PATH' and k in env for k in before))
        self.assertEqual(before, dict(os.environ))
        self.assertFalse(dest.exists())
        (self.folder / 'alias').symlink_to(self.root)
        for bad in (self.root, self.maps / 'new', self.folder / 'alias/new', self.folder):
            with self.assertRaises(ValueError):
                science.sync_command(self.context, bad)
        for invalid in ('latest', '--all', '../roman_0001.pmap', 'roman_0001.pmap\n'):
            with self.assertRaises(ValueError):
                science.sync_command(invalid, dest)


if __name__ == '__main__':
    unittest.main()
