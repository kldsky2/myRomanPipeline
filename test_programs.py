"""Synthetic MAST contracts only. No archive or filesystem access."""
import json
import unittest
from unittest.mock import MagicMock, patch

if __package__:
    from . import roman_archive as archive, roman_programs as programs
else:
    import roman_archive as archive
    import roman_programs as programs

coord = programs.coord


def ca(key, pid='42'):
    return dict(obs_id=key, obsid=key, proposal_id=pid, obs_collection='ROMAN',
                dataRights='PUBLIC', filters='F158', dataURL=coord.PREFIX + key + '_cal.asdf',
                obs_title='Observation', proposal_pi='Surname', target_name='Synthetic', t_min=60000)


def wf(key, pid=42):
    return dict(fileSetName=key, program=pid, optical_element='F158', access='PUBLIC',
                program_title='Example', pi_name='A. Surname', visit_id='V1', visit=1,
                detector='WFI02', exposure_start_time='2023-02-25T00:00:00',
                productLevel='2', s_region='CIRCLE 1 2 0.1')


class Programs(unittest.TestCase):
    def setUp(self):
        self.ca = [ca(k) for k in 'abcde']
        self.wf = [wf(k) for k in 'abcde']
        self.calls = []
        self.change = lambda url, data: None
        for target, attr, value in [(coord, 'public_session', MagicMock()),
                                    (coord, 'get', self.reply), (programs, '_PAGE', 3)]:
            p = patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def reply(self, session, url, **kwargs):
        if url == coord.CAOM:
            q = json.loads(kwargs['params']['request'])
            p, size, n = q['page'], q['pagesize'], len(self.ca)
            rows = self.ca[(p-1)*size:p*size]
            data = dict(status='COMPLETE', data=rows, paging=dict(page=p, pageSize=size,
                        rows=len(rows), rowsTotal=n, rowsFiltered=n, pagesFiltered=(n+size-1)//size))
        elif url == coord.SEARCH:
            q = kwargs['json']
            i = q['offset']
            data = dict(search_params=q, results=self.wf[i:i+q['limit']], totalResults=len(self.wf))
        elif url == coord.LIST_API:
            q = kwargs['params']
            data = dict(products=[dict(dataset=k, filename=k+'_cal.asdf', access='PUBLIC',
                        jdaviz_uri=coord.PREFIX+k+'_cal.asdf', size=12, category='2', file_suffix='_cal')
                        for k in q['dataset_ids'].split(',')])
        else:
            raise AssertionError(url)
        self.calls.append((url, q))
        self.change(url, data)
        return data

    def test_inventory_round_trip(self):
        m = programs.search(['00042', '42'])
        self.assertEqual(m['gaps'], [])
        self.assertEqual(m['pids'], ['42'])
        self.assertEqual(m['overlap'], {'CAOM+WFI': 5})
        self.assertEqual([q['page'] for u, q in self.calls if u == coord.CAOM], [1, 2])
        self.assertEqual([q['offset'] for u, q in self.calls if u == coord.SEARCH], [0, 2])
        c, w = self.calls[0][1], self.calls[2][1]
        self.assertEqual(c['service'], 'Mast.Caom.Filtered')
        self.assertNotIn('position', c['params'])
        self.assertEqual(c['params']['filters'][-1], dict(paramName='proposal_id', values=['42']))
        self.assertEqual(w['conditions'], [{'program': '42'}])
        self.assertNotIn('target', w)
        self.assertTrue({'program', 'program_title', 'pi_name'} <= set(w['select_cols']))
        loaded = archive.load(archive.freeze(m))
        self.assertEqual(len(loaded['files']), 5)
        parent = loaded['parents']['a']
        self.assertEqual((parent['pid'], parent['title'], parent['pi'], parent['target']),
                         ('42', 'Example', 'A. Surname', 'Synthetic'))
        self.assertEqual(parent['indices']['CAOM']['obs_title'], 'Observation')
        self.assertEqual(parent['indices']['WFI']['visit'], 1)
        obs = archive.observation('a', parent)
        self.assertEqual((obs['visit'], obs['detector'], obs['region']), ('V1', 'WFI02', 'CIRCLE 1 2 0.1'))

    def test_census(self):
        self.ca = [ca('a'), ca('b', '00043')]
        self.wf = [wf('b', 43), wf('c', 44)]
        m = programs.search(None)
        self.assertFalse(m['inventory'])
        self.assertEqual(m['gaps'], [])
        self.assertEqual(m['files'], [])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0][1]['params']['filters'], [dict(paramName='obs_collection', values=['ROMAN'])])
        self.assertEqual(self.calls[1][1]['conditions'], [])
        self.assertEqual({p['pid'] for p in m['parents'].values()}, {'42', '43', '44'})
        self.assertEqual(m['parents']['a']['t_min'], 60000)

    def test_invalid_inputs_do_not_query(self):
        for arg in ([], '', '42', [42], [''], ['+42'], ['４２'], ['42', '42 '], ['1.0']):
            with self.assertRaises(ValueError):
                programs.search(arg)
        coord.public_session.assert_not_called()

    def test_wrong_pid_and_missing_id(self):
        self.ca = [ca('a', '43'), ca('b', None), ca('r00043_example')]
        self.wf = [wf('c', 43), wf('d', 42.0)]
        m = programs.search(['42'], inventory=False)
        self.assertFalse(m['parents'])
        self.assertEqual(len(m['gaps']), 2)
        self.assertEqual(len(self.calls), 2)

    def test_separate_queries(self):
        self.ca, self.wf = [ca('a')], [wf('b', 43)]
        m = programs.search(['42', '43'], inventory=False)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(set(m['parents']), {'a', 'b'})
        self.assertEqual(len(m['gaps']), 2)

    def test_duplicates_and_conflicts(self):
        self.ca = [ca('a'), ca('a'), ca('b')]
        self.wf = [wf('b', 43)]
        m = programs.search(None, inventory=False)
        self.assertEqual(list(m['parents']), ['a'])
        self.assertTrue(m['gaps'])

    def test_nonpublic_never_inventoried(self):
        self.ca = [ca('a')]
        self.wf = [dict(wf('a'), access='RESTRICTED')]
        m = programs.search(['42'])
        self.assertTrue(m['gaps'])
        self.assertFalse(m['parents'])
        self.assertEqual(len(self.calls), 2)

    def test_incomplete_pages(self):
        def corrupt(url, data):
            if url == coord.CAOM and data['paging']['page'] == 2:
                data['paging']['rowsTotal'] += 1
            if url == coord.SEARCH and data['search_params']['offset']:
                data['results'] = data['results'][1:]
        self.change = corrupt
        m = programs.search(None)
        self.assertEqual(len(m['gaps']), 2)
        self.assertEqual(set(m['parents']), set('abc'))
        self.assertFalse(any(s['ok'] for s in m['sources'].values()))

    def test_failed_source(self):
        def fail(url, data):
            if url == coord.CAOM:
                raise TimeoutError('private detail')
        self.change = fail
        m = programs.search(None)
        self.assertEqual(m['overlap'], {'WFI': 5})
        self.assertIn('TimeoutError', m['gaps'][0])
        self.assertNotIn('private detail', str(m))

    def test_single_row_pages(self):
        with patch.object(programs, '_PAGE', 1):
            m = programs.search(None)
        self.assertFalse(m['gaps'])
        self.assertEqual(m['overlap'], {'CAOM+WFI': 5})
        self.assertEqual(len(self.calls), 10)

    def test_product_truncation(self):
        def truncate(url, data):
            if url == coord.LIST_API:
                data['next'] = 'unresolved'
        self.change = truncate
        m = programs.search(['42'])
        self.assertFalse(m['files'])
        self.assertTrue(any('pagination unresolved' in g for g in m['gaps']))

    def test_empty(self):
        self.ca, self.wf = [], []
        m = programs.search(['42'], inventory=False)
        self.assertEqual(m['gaps'], [])
        self.assertEqual(m['parents'], {})




class ProgramCLI(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root/'two.json'
        self.m = dict(schema=1,position=None,parents={},files=[],sources={},gaps=[])
        for pid,visit,sca,band,time in [('42',1,1,'F158',60000), ('42',1,2,'F158',60000),
                ('42',2,1,'F158',60000.5), ('42',3,1,'F158',60002), ('43',4,1,'F062',60005)]:
            key = f'r{int(pid):05d}{visit:014d}_0001_wfi{sca:02d}_{band.lower()}'
            self.m['parents'][key] = dict(pid=pid,band=band,region='CIRCLE 0 0 0.1',
                exposure_start_time=time,detector=f'WFI{sca:02d}',target='Cluster',indices={})
            name = key+'_cal.asdf'
            self.m['files'].append(dict(access='PUBLIC',level='2',kind='cal',name=name,
                uri=coord.PREFIX+name,size=12,parents=[key]))

    def freeze(self):
        with patch.object(programs,'search',return_value=self.m) as q:
            self.assertEqual(archive.main(['--pid','00042','42','43','--save',str(self.path),
                                          '--out',str(self.root/'cache'),'--plan']),0)
            q.assert_called_once_with(['42','43'],inventory=True,runner=unittest.mock.ANY,source='both')
        self.assertEqual(len(archive.load(json.loads(self.path.read_text()))['files']),5)

    def test_transfer_selection(self):
        self.freeze()
        args = ['--manifest',str(self.path),'--out',str(self.root/'cache'),'--download']
        with patch.object(archive,'transfer',return_value='mock') as transfer, patch.object(coord,'public_session',MagicMock()):
            self.assertEqual(archive.main(args),1)
            transfer.assert_not_called()
            self.assertEqual(archive.main(args+['--pid','43','--level','2','--kind','cal']),0)
            self.assertEqual(transfer.call_count,1)
            self.assertTrue(transfer.call_args.args[1]['name'].startswith('r00043'))

    def test_epoch_gate_and_replay(self):
        self.freeze()
        dest=self.root/'reports'
        with patch.object(programs,'search',side_effect=AssertionError), patch.object(archive,'program_guide',side_effect=AssertionError):
            self.assertEqual(archive.main(['--manifest',str(self.path),'--list-pids','--min-epochs','2',
                                           '--keyword','cluster','--out',str(dest)]),0)
        result, = json.loads((dest/'programs.json').read_text())['programs']
        self.assertEqual((result['pid'],result['recognized_exposures'],result['epochs_lower_bound']),('42',3,2))
        self.assertEqual(result['listed_products'],4)

    def test_disjoint(self):
        list(self.m['parents'].values())[3]['region']='CIRCLE 20 30 0.1'
        self.freeze()
        self.assertEqual(archive.main(['--manifest',str(self.path),'--list-pids','--min-epochs','2',
                                       '--out',str(self.root/'separate')]),1)

    def test_wrong_pid_and_guard(self):
        with patch.object(programs,'search',return_value=self.m) as q:
            self.assertEqual(archive.main(['--pid','42','--download']),1)
            q.assert_not_called()
            self.assertEqual(archive.main(['--pid','42','--save',str(self.path)]),1)
            self.assertFalse(self.path.exists())

    def test_guide(self):
        html = '<table><tr><th>ID</th><th>Program Title</th></tr><tr><td>00042</td><td>Title</td><td>PI</td><td>Analysis</td></tr></table>'
        entry, = archive.parse_guide(archive.IPAC,html)
        self.assertEqual(entry['pid'],'42')
        with patch.object(archive,'program_guide',return_value=({'42':[entry]},[])),patch.object(programs,'search',side_effect=AssertionError):
            self.assertEqual(archive.main(['--pid','42','--guide-only','--info','--out',str(self.root/'docs')]),0)
        row, = json.loads((self.root/'docs/programs.json').read_text())['programs']
        self.assertIsNone(row['visits'])
        self.assertEqual(row['archive'],'NOT_QUERIED')


if __name__ == '__main__':
    unittest.main()
