import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import torch
from experiment import build,ids
from phrases import rank

class Phrases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model=build(49).eval()
        self.q=ids('盘里有苹果、葡萄。只能选第一种。我爱吃')
        self.a=ids("苹果")+[0]
        self.b=ids("葡萄")+[0]

    @torch.no_grad()
    def test_all_tokens(self):
        row=rank(self.model,self.q,[self.a,self.a])
        self.assertEqual(len(row),1)
        score=0.
        for i,t in enumerate(self.a):
            x=torch.tensor([self.q+self.a[:i]])
            score+=self.model(x,logits_mode='last')[0,0].log_softmax(-1)[t].item()
        self.assertAlmostEqual(score,row[0]["logp"],places=5)

    def test_hard_and_soft(self):
        items=[self.a,self.b]
        response=rank(self.model,self.q,items,check=lambda p,c: c!=tuple(self.b))
        self.assertEqual([r["ids"] for r in response],[tuple(self.a)])
        self.assertEqual(rank(self.model,self.q,items,check=lambda p,c:False),[])
        with self.assertRaises(ValueError):rank(self.model,self.q,[[9999]])
        with self.assertRaises(ValueError):rank(self.model,self.q,[[1]*40])
        boost=rank(self.model,self.q,items,bonus=lambda p,c:100. if c==tuple(self.b) else 0.)
        self.assertEqual(boost[0]['ids'],tuple(self.b))

if __name__=='__main__':unittest.main()
