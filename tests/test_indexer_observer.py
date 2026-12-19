import sys
from dataclasses import replace
import torch
from nanochat.gpt import GPT
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.model_config import bind_model_config
from test_checkpoint_manager import make_tokenizer, small_config
from scripts.indexer_train import run


def test_indexer_only(tmp_path, monkeypatch):
    tok = make_tokenizer()
    cfg = replace(small_config(tok), dsa_top_k=2, compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    src, dst = tmp_path/"original", tmp_path/"trained"
    save_checkpoint(src, 1, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    data = tmp_path/"train.jsonl"
    data.write_text('{"text":"abcdefgh"}\n{"text":"mnopqrst"}\n')
    monkeypatch.setattr(sys, "argv", ["indexer", "--source-dir", str(src), "--source-step", "1",
                                     "--data", str(data), "--output-dir", str(dst), "--initial-k", "5"])
    val = tmp_path/"val.jsonl"
    val.write_text('{"text":"ijklmnop"}\n')
    sys.argv.extend(["--validation", str(val), "--min-mass", "0.01"])
    run()
    trained, _, _ = build_model(dst, 2, torch.device("cpu"), "eval")
    changes = [n for n, v in trained.named_parameters() if not torch.equal(v, model.state_dict()[n])]
    assert changes and all(".index_" in key for key in changes)


def test_csa_matches_masked():
    import torch.nn.functional as F
    from nanochat.attention.csa2 import CompressedSparseAttention
    cfg = replace(small_config(make_tokenizer()), attention_variant="csa2", sparse_budget=2)
    layer = CompressedSparseAttention(cfg, 0)
    x = torch.randn(2, 70, 32, requires_grad=True)
    cs = (torch.ones(1,70,1,16), torch.zeros(1,70,1,16))
    state = {}
    y = layer(x, cs, (-1, 0), None, shared=state)
    mask = state["mask"]
    q = layer.c_q(x).view(2,70,1,32)
    ref = F.scaled_dot_product_attention(q.transpose(1,2), state["keys"][:,None],
                                          state["values"][:,None], attn_mask=mask[:,None])
    ref = layer.c_proj(ref[:,0])
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x, retain_graph=True)[0],
                               torch.autograd.grad(ref.sum(), x)[0], atol=2e-6, rtol=1e-4)
