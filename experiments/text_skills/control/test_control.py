import sys,unittest,tempfile,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import text_control as c
import torch
from nanochat.gpt import GPT,GPTConfig


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(92)
        self.m=GPT(GPTConfig(sequence_len=32,n_embd=32,n_head=4,n_kv_head=2,n_layer=2,vocab_size=64,compute_dtype='float32'))
        self.m.init_weights()
        self.m.configure_attention_backend('cpu','sdpa')
        self.m.eval().requires_grad_(False)
        self.head=c.Control(32,12)
    def test_input_only_and_zero_init(self):
        a=self.m(torch.tensor([[1,2,3,4,5]]),logits_mode='hidden')
        b=self.m(torch.tensor([[1,2,3,7,8]]),logits_mode='hidden')
        torch.testing.assert_close(a[:,2],b[:,2])
        torch.testing.assert_close(self.head.inspect(a[:,2]),self.head.inspect(b[:,2]))
        torch.testing.assert_close(self.head.change(a,1,'温和'),a,atol=0,rtol=0)
        with self.assertRaises(ValueError):self.head.change(a,True,'温和')
    def test_update_and_identity(self):
        opt=torch.optim.AdamW(self.head.parameters(),lr=.003)
        saved=copy.deepcopy(self.m.state_dict())
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            loss,_=c.objective(self.m,self.head,([1,2,3,4,5],2,[4,5,6],1,2),{'tone':'正式','level':1})
            loss.backward()
            if step:
                for p in self.head.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm()>0)
            opt.step()
        self.assertTrue(all(p.grad is None for p in self.m.parameters()))
        torch.testing.assert_close(self.m.state_dict(),saved,rtol=0,atol=0)
        h=torch.rand(1,32)
        self.assertFalse(torch.equal(self.head.change(h,1,'正式'),self.head.change(h,0,'正式')))
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'t.pt'
            torch.save(dict(base={'id':1},schema=c.SCHEMA,weights=self.head.state_dict(),rank=12),f)
            with self.assertRaises(ValueError): c.restore(f,self.m,{'id':2},'cpu')
            clone=c.restore(f,self.m,{'id':1},'cpu')
            torch.testing.assert_close(clone.state_dict(),self.head.state_dict(),rtol=0,atol=0)
if __name__=='__main__':unittest.main()
