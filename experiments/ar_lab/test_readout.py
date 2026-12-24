import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import torch
import torch.nn.functional as F
from experiment import build, data
from nanochat.engine import KVCache


class TestReadout(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model=build(151).eval()
        self.x=torch.tensor([[1,2,3,4,5,6,7,8],[2,5,6,4,9,10,8,5]])

    def test_native_readout(self):
        h = self.model(self.x, logits_mode="hidden")
        z = self.model._project_logits(h)
        self.assertEqual(z.size(-1), self.model.config.vocab_size)
        torch.testing.assert_close(z, self.model(self.x))
        torch.testing.assert_close(z[:, -1], self.model(self.x, logits_mode="last")[:, 0])

    def test_no_future_dependencies(self):
        m=self.model
        a=m(self.x)
        y=self.x.clone(); y[:,5:]=11
        b=m(y)
        torch.testing.assert_close(a[:,:5],b[:,:5],rtol=1e-5,atol=1e-6)
        self.assertFalse(torch.equal(a[:,5:],b[:,5:]))

    def test_cache_and_chunks(self):
        m=self.model
        c=m.config
        z=m(self.x)
        for sizes in ((4,1,1,1,1),(1,)*8,(3,2,3)):
            cache=KVCache(2,c.n_kv_head,8,c.attention_head_dim,c.n_layer,'cpu',m.compute_dtype,
                kv_layers=m.kv_cache_layers())
            n=0
            for length in sizes:
                end=n+length
                zt=m(self.x[:,n:end],kv_cache=cache,logits_mode='last')[:,0]
                self.assertEqual(cache.get_pos(),end)
                torch.testing.assert_close(zt,z[:,end-1],rtol=2e-5,atol=2e-6)
                n=end

    def test_masked_training(self):
        m = self.model
        labels = torch.tensor([[-1]*6+[4,5], [-1]*6+[6,7]])
        valid = labels >= 0
        expected = F.cross_entropy(m(self.x)[valid], labels[valid])
        loss = m(self.x, labels)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for p in (m.lm_head.weight, m.transformer.wte.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)

    def test_target_outside_top_four(self):
        m = self.model
        logits = m(self.x)
        gold = logits.argmin(-1)
        self.assertFalse((logits.topk(4, -1).indices == gold[..., None]).any())
        loss = m(self.x, gold)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(m.lm_head.weight.grad.norm().item(), 0.)

    def test_split(self):
        tr,te=data()
        self.assertEqual((len(tr),len(te)),(140,40))
        self.assertTrue({tuple(q) for q,_ in tr}.isdisjoint(tuple(q) for q,_ in te))
        self.assertEqual({tuple(y) for _,y in tr},{tuple(y) for _,y in te})
        for j in range(0,len(te),4):
            a,b,c,d=[y for _,y in te[j:j+4]]
            self.assertTrue(a==d and b==c and a!=b)

if __name__=='__main__':unittest.main()
