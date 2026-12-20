import pytest
import torch

from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat import mtp_decode
from test_checkpoint_manager import make_tokenizer


@pytest.mark.parametrize("route", ["dense", "gdn_qsa", "kda_dsa"])
def test_verified_cache_continuation(route, monkeypatch):
    torch.manual_seed(59)
    tok = make_tokenizer()
    options = {"dense": {}, "gdn_qsa": dict(qsa_budget=8,text_profile="qwen4",ngram_buckets=37),
               "kda_dsa": dict(attention_variant="kda+dsa",sparse_budget=4)}[route]
    config = GPTConfig(n_layer=4,n_head=4,n_kv_head=4,n_embd=32,sequence_len=32,
                       vocab_size=tok.get_vocab_size(),compute_dtype="float32",mtp_attention=True,**options)
    model = GPT(config)
    model.init_weights()
    model.eval()
    model.configure_attention_backend("cpu","sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight,std=.04)
    engine = Engine(model,tok)
    prompt = [10,21,32,43]
    args = dict(max_tokens=10,temperature=0,enable_tools=False,stop_on_terminal=False)
    expected = list(engine.generate_steps(prompt,**args))
    assert list(engine.generate_steps(prompt,speculative=True,**args))==expected
    for decisions in ((True,), (False,), (True,False), (False,True)):
        calls = []
        def controlled(model, hidden, ids):
            i = len(calls)
            accept = decisions[i%len(decisions)]
            token = expected[2*i+1].token_ids[0]
            calls.append(accept)
            return ids.new_tensor([[token if accept else (token+1)%config.vocab_size]])
        monkeypatch.setattr(mtp_decode,"draft_token",controlled)
        assert list(engine.generate_steps(prompt,speculative=True,**args))==expected
        assert len(calls)==5
    monkeypatch.setattr(tok,"get_bos_token_id",lambda: expected[1].token_ids[0])
    args["stop_on_terminal"] = True
    monkeypatch.setattr(mtp_decode,"draft_token",lambda model,h,ids: ids.new_tensor([[7]]))
    assert list(engine.generate_steps(prompt,speculative=True,**args))==list(engine.generate_steps(prompt,**args))
