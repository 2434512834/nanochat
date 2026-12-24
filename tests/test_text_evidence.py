import unittest
from concurrent.futures import ThreadPoolExecutor
from inspect import signature
from unittest.mock import patch
import torch
from nanochat.gpt import GPT,GPTConfig
from nanochat.training_routes.evidence import evidence_loss,Link


class TestEvidence(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.m=GPT(GPTConfig(n_layer=2,n_embd=32,n_head=4,n_kv_head=2,vocab_size=64,
                             sequence_len=12,compute_dtype="float32"))
        self.m.init_weights()
        self.m.configure_attention_backend("cpu","sdpa")
        self.x=torch.tensor([[4,5,6,7,8,9],[6,7,8,9,8,7]])
        self.y=torch.full_like(self.x,-1)
        self.y[:,-1]=self.x[:,2]
        self.link=Link(1,3,1,5,1,3)

    def test_projected_probability_and_grad(self):
        m,x,y=self.m,self.x,self.y
        before=m(x).detach()
        found=[]
        def observe(attn,args):
            q,k,_=attn.project(*args[:2])
            p=(k[1,:,1] @ q[1,5,3] / 8**.5).softmax(0)
            found.append(-p[1:3].sum().log())
        hook=m.transformer.h[-1].attn.register_forward_pre_hook(observe)
        total,ce,aux=evidence_loss(m,x,y,[self.link],weight=.25)
        hook.remove()
        torch.testing.assert_close(aux,found[0])
        torch.testing.assert_close(total,ce+.25*aux)
        total.backward()
        self.assertGreater(m.transformer.h[-1].attn.c_q.weight.grad.abs().max().item(),0.)
        torch.testing.assert_close(m(x),before)
        self.assertFalse(m.transformer.h[-1].attn._forward_pre_hooks)

    def test_boundaries_and_failures(self):
        m,x,y=self.m,self.x,self.y
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            evidence_loss(m, x+64, y, [self.link], weight=.1)
        docs=torch.tensor([[0,0,1,1,0,0]]*2)
        for ls in ([],[self.link,self.link],[Link(0,0,0,2,2,3)],[Link(0,0,0,3,-1,2)]):
            with self.assertRaises(ValueError):
                evidence_loss(m,x,y,ls,weight=.1)
        with self.assertRaises(ValueError):
            evidence_loss(m,x,y,[self.link],weight=.1,document_ids=docs)
        with self.assertRaises(ValueError):
            evidence_loss(m,x,y,[Link(0,0,0,5,1,2)],weight=.1,document_ids=docs)
        with patch.object(m,'forward',side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                evidence_loss(m,x,y,[self.link],weight=.1)
        self.assertFalse(m.transformer.h[-1].attn._forward_pre_hooks)
        m.window_sizes[0]=(1,0)
        with self.assertRaises(ValueError):
            evidence_loss(m,x,y,[Link(0,0,0,5,1,2)],weight=.1)

    def test_observation_is_local_to_experiment(self):
        m,x,y=self.m,self.x,self.y
        self.assertNotIn("_evidence", signature(m.forward).parameters)
        self.assertNotIn("evidence", signature(m.transformer.h[0].forward).parameters)
        attn=m.transformer.h[-1].attn
        before=m(x).detach()
        forward=m.forward
        def interleaved(*args, **kwargs):
            with ThreadPoolExecutor(max_workers=1) as pool:
                torch.testing.assert_close(pool.submit(forward, x).result(), before)
            return forward(*args, **kwargs)
        with patch.object(m, "forward", side_effect=interleaved), patch.object(
                attn, "project", wraps=attn.project) as project:
            total,_,_=evidence_loss(m,x,y,[self.link,Link(0,0,0,4,1,2)],weight=.1)
            self.assertEqual(project.call_count,2)
        total.backward()
        for block in m.transformer.h:
            self.assertFalse(block.attn._forward_pre_hooks)
            self.assertGreater(block.attn.c_q.weight.grad.abs().max().item(),0.)
        with patch.object(attn, "project", side_effect=RuntimeError("projection failed")):
            with self.assertRaisesRegex(RuntimeError, "projection failed"):
                evidence_loss(m,x,y,[self.link],weight=.1)
        self.assertFalse(attn._forward_pre_hooks)
        torch.testing.assert_close(m(x),before)

    def test_isolation(self):
        m,x,y=self.m,self.x,self.y
        links=[Link(0,3,0,5,4,5),Link(0,1,1,3,2,3)]
        docs=torch.tensor([[0,0,1,1,0,0]]*2)
        def calc(z):
            return evidence_loss(m,z,y,links,weight=.1,document_ids=docs,reset_positions=True)[2]
        other=x.clone()
        other[:,:2]=12
        torch.testing.assert_close(calc(x),calc(other))
        self.assertTrue(torch.isfinite(calc(x)))


if __name__=="__main__":
    unittest.main()
