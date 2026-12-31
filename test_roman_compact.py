import unittest
from roman import compact


class Compact(unittest.TestCase):
    def expand(self, line):
        name, *args = line.split()
        return compact(name, args)

    def test_archive(self):
        self.assertEqual(self.expand('archive target.json 13 150'), ['--manifest','target.json','--ids','13','150'])
        self.assertEqual(self.expand('archive target.json 8 --download')[-1], '--download')
        for line in ['archive a.json --download','archive a.json 1 x --download','archive a.json 8 --all --download']:
            with self.assertRaises(ValueError): self.expand(line)

    def test_summary(self):
        self.assertEqual(self.expand('summary F062 cal --verbose'), ['--filters','F062','--kind','cal','--verbose'])

    def test_difference(self):
        self.assertEqual(self.expand('difference A_cal.asdf B_cal.asdf --out test'),
                         ['search','--pair','A_cal.asdf','B_cal.asdf','--full-frame','--out','test'])

    def test_followup(self):
        self.assertEqual(self.expand('vet diff D00005 D00002'),
                         ['--difference','diff','--sources','D00005','D00002','--local','data/L2','--out','vet_diff'])
        self.assertEqual(self.expand('target diff --top 3 --local other --out myrun'),
                         ['--difference','diff','--top','3','--local','other','--out','myrun'])
        self.assertNotIn('--sources', self.expand('vet diff --top 2'))

    def test_target_ids_before_coordinates(self):
        self.assertEqual(self.expand('target difference D00005 D00002'),
                         ['--difference','difference','--sources','D00005','D00002',
                          '--local','data/L2','--out','target_difference'])
        self.assertEqual(self.expand('target diff D00005 --out lab --filters F062'),
                         ['--difference','diff','--sources','D00005','--out','lab','--filters','F062','--local','data/L2'])

    def test_selection_conflicts(self):
        for line in ['summary F062 --filters F158','summary cal --kind cat',
                     'target diff D00001 --top 3','vet diff D00005 --sources D00009']:
            with self.assertRaises(ValueError): self.expand(line)

    def test_coordinates(self):
        self.assertEqual(self.expand('target 266 -30'), ['266','-30','--local','data/L2','--out','target'])
        with self.assertRaises(ValueError): self.expand('archive a.json 8 --ids 9 --download')

    def test_old(self):
        for line in ['archive 266 -30 --save a.json','archive --manifest target.json --ids 8',
                     'target 266 -30 --local data --out test','target --plot-only old --out new',
                     'vet --difference diff --local data --out test','difference search --pair a b --full-frame --out x',
                     'summary --filters F062 --kind cal']:
            self.assertEqual(self.expand(line), line.split()[1:])
