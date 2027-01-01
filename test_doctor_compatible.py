import unittest
from roman_doctor_compatible import select


def row(v,*deps):
    return dict(latest=v, requires=list(deps),requires_python=None)


class Compat(unittest.TestCase):
    def setUp(self):
        self.local={'stcal':('1.21.0',['drizzle<3.1'],[]),'drizzle':('3.0',[],[]),
                    'romancal':('1.2',['drizzle<3.1'],[]),'rad':('1',[],[])}

    def test_skip_one_not_all(self):
        chosen,why=select(self.local,{'stcal':[row('1.22.1','drizzle>=3.1')],'rad':[row('2')]})
        self.assertEqual(chosen,{'rad':'2'})
        self.assertIn('drizzle',why['stcal'])

    def test_highest_compatible(self):
        versions=[row('1.21.1'),row('1.22.1','drizzle>=3.1'),row('1.21.2','drizzle<3.1')]
        self.assertEqual(select(self.local,{'stcal':versions})[0],{'stcal':'1.21.2'})

    def test_joint_only(self):
        self.local['romancal']=('1.2',['stcal<2'],[])
        self.assertEqual(select(self.local,{'stcal':[row('2')],'romancal':[row('2','stcal>=2')]})[0],{'stcal':'2','romancal':'2'})

    def test_reverse(self):
        self.local['consumer']=('1',['rad<2'],[])
        self.assertEqual(select(self.local,{'rad':[row('2'),row('1.5')]})[0],{'rad':'1.5'})

    def test_preflight_refusal(self):
        def check(pins):
            if 'rad==2' in pins:
                raise ValueError('unmanaged')
        chosen,why=select(self.local,{'rad':[row('2')],'stcal':[row('1.22')]},check)
        self.assertEqual(chosen,{'stcal':'1.22'})
        self.assertIn('unmanaged',why['rad'])
