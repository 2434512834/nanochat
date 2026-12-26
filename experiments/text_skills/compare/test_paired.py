import unittest

if __name__ == "__main__" and not __package__:
    from paired import summarize
else:
    from experiments.text_skills.compare.paired import summarize


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.a=dict(target='demo',track='closed',skill='essay',kind='writing',group='one',id='a',outcome='win')
    def test_paired(self):
        b=dict(self.a,id='b',outcome='tie')
        c=dict(self.a,id='c',group='two',outcome='both_failed')
        x=summarize([self.a,b,c],500)[0]
        self.assertEqual(x['scenario_mean'],.375)
        self.assertEqual(x['counts']['both_failed'],1)
        self.assertEqual(x['bootstrap95'],[0,.75])
        self.assertRaises(ValueError,summarize,[self.a,self.a])
    def test_boolean(self):
        r=dict(self.a,kind='objective',ours=False,theirs=True)
        x=summarize([r])[0]
        self.assertEqual(x['scenario_mean'],-1)
        self.assertIsNone(x['bootstrap95'])
        self.assertRaises(ValueError,summarize,[dict(r,ours='false')])
if __name__=='__main__':unittest.main()
