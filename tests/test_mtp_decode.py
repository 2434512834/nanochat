import pytest
import torch

from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat import mtp_decode
from test_checkpoint_manager import make_tokenizer


def test_incremental_draft_features_match_full_prefix(monkeypatch):
    torch.manual_seed(5)
    config = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=32, sequence_len=16,
                       vocab_size=64, compute_dtype="float32", mtp_attention=True)
    model = GPT(config).eval()
    model.init_weights()
    monkeypatch.setattr(mtp_decode, "greedy", lambda model, features: features[:, -1])
    states = torch.randn(1, 9, 32)
    teachers = torch.randint(0, 64, (1, 9))
    cache = mtp_decode.DraftCache(9)
    start = 0
    with torch.inference_mode():
        for end in (3, 5, 7, 9):
            expected = mtp_decode.draft_token(model, states[:, :end], teachers[:, :end])
            actual = mtp_decode.cached_draft_token(model, states[:, start:end], teachers[:, start:end], cache)
            torch.testing.assert_close(actual, expected)
            start = end


@pytest.mark.parametrize("route", ["dense", "gdn_qsa", "kda_dsa"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("limit", [10, 11])
def test_verified_cache_continuation(route, cached, limit, monkeypatch):
    torch.manual_seed(59)
    tok = make_tokenizer()
    options = {"dense": {}, "gdn_qsa": dict(qsa_budget=8,text_profile="qwen4", attention_layout="grouped-qsa",ngram_buckets=37),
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
    args = dict(max_tokens=limit,temperature=0,enable_tools=False,stop_on_terminal=False)
    expected = list(engine.generate_steps(prompt,**args))
    speculative = dict(speculative=True, mtp_draft_cache=cached)
    draft_function = "cached_draft_token" if cached else "draft_token"
    assert list(engine.generate_steps(prompt,**speculative,**args))==expected
    for decisions in ((True,), (False,), (True,False), (False,True)):
        calls = []
        def controlled(model, hidden, ids, *cache):
            i = len(calls)
            accept = decisions[i%len(decisions)]
            token = expected[2*i+1].token_ids[0]
            calls.append(accept)
            return ids.new_tensor([[token if accept else (token+1)%config.vocab_size]])
        monkeypatch.setattr(mtp_decode,draft_function,controlled)
        assert list(engine.generate_steps(prompt,**speculative,**args))==expected
        # Draft only when the verified pair will feed another prediction.
        assert len(calls) == (limit - 1) // 2
    monkeypatch.setattr(tok,"get_bos_token_id",lambda: expected[1].token_ids[0])
    args["stop_on_terminal"] = True
    monkeypatch.setattr(mtp_decode,draft_function,lambda model,h,ids,*cache: ids.new_tensor([[7]]))
    assert list(engine.generate_steps(prompt,**speculative,**args))==list(engine.generate_steps(prompt,**args))


@pytest.mark.parametrize("limit", [1, 2, 10])
@pytest.mark.parametrize("cached", [False, True])
def test_mtp_at_last_rotary_position(limit, cached):
    from nanochat.context_policy import resolve_context_policy
    from test_engine import ByteTokenizer

    torch.manual_seed(59)
    config = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=32, sequence_len=2,
                       long_window=20, vocab_size=300, compute_dtype="float32", mtp_attention=True)
    model = GPT(config).eval()
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    policy = resolve_context_policy(config, validation_mode=True, candidate_max_len=21)
    engine = Engine(model, ByteTokenizer(), policy)
    prompt = list(range(1, 22 - limit))
    assert len(prompt) + limit - 1 == model.rotary_seq_len
    args = dict(max_tokens=limit, temperature=0, enable_tools=False, stop_on_terminal=False)
    expected = list(engine.generate_steps(prompt, **args))
    assert len(expected) == limit
    assert list(engine.generate_steps(prompt, speculative=True, mtp_draft_cache=cached, **args)) == expected
    for count in (2, 3):
        assert list(engine.generate_steps(prompt, speculative=True, mtp_draft_tokens=count,
                                          mtp_draft_cache=cached, **args)) == expected


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("profile", ["native", "qwen4"])
@pytest.mark.parametrize("cached", [False, True])
def test_recursive_drafts_verify_and_resume(device, count, profile, cached, monkeypatch):
    torch.manual_seed(59)
    tokenizer = make_tokenizer()
    hybrid = dict(qsa_budget=8, attention_layout="grouped-qsa", ngram_buckets=37) if profile == "qwen4" else {}
    config = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=32, sequence_len=32,
                       vocab_size=tokenizer.get_vocab_size(), compute_dtype="float32",
                       mtp_attention=True, text_profile=profile, **hybrid)
    model = GPT(config).to(device).eval()
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.04)
    engine = Engine(model, tokenizer)
    prompt = [10, 21, 32, 43]
    args = dict(max_tokens=13, temperature=0, enable_tools=False, stop_on_terminal=False)
    expected = list(engine.generate_steps(prompt, **args))
    spec = dict(speculative=True, mtp_draft_tokens=count, mtp_draft_cache=cached)
    assert list(engine.generate_steps(prompt, **spec, **args)) == expected
    for mismatch in (None, *range(count)):
        seen = []

        def controlled(model, states, teachers, *draft_args):
            if cached:
                caches, width, tail = draft_args
                offset = caches[0].length
                for cache in caches[:width]:
                    cache.length += states.size(1) - tail
            else:
                width, = draft_args
                offset = 0
            start = offset + states.size(1) - len(prompt) + 1
            candidates = [step.token_ids[0] for step in expected[start:start + width]]
            if not seen and mismatch is not None:
                candidates[mismatch] = (candidates[mismatch] + 1) % config.vocab_size
            seen.append(start)
            return teachers.new_tensor([candidates])

        name = "cached_recursive_drafts" if cached else "recursive_drafts"
        monkeypatch.setattr(mtp_decode, name, controlled)
        assert list(engine.generate_steps(prompt, **spec, **args)) == expected
        assert seen[1] == (count + 2 if mismatch is None else mismatch + 3)


@torch.inference_mode()
def test_recursive_cache_matches_full_drafts_after_teacher_changes():
    torch.manual_seed(41)
    config = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=32, sequence_len=16,
                       vocab_size=64, compute_dtype="float32", mtp_attention=True)
    model = GPT(config).eval()
    model.init_weights()
    torch.nn.init.normal_(model.lm_head.weight, std=0.1)
    hidden = torch.randn(1, 12, 32)
    tokens = torch.randint(0, 64, (1, 13))
    caches = [mtp_decode.DraftCache(12) for _ in range(3)]
    start = 0
    for end in (1, 3, 4, 8, 12):
        teachers = tokens[:, 1:end + 1]
        expected = mtp_decode.recursive_drafts(model, hidden[:, :end], teachers, 3)
        tail = min(2, end)
        actual = mtp_decode.cached_recursive_drafts(
            model, hidden[:, start:end], teachers[:, start:end], caches, 3, tail,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        start = end - tail
