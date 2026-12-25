import sys
import json
import pytest
from dataclasses import replace
import torch
from nanochat.gpt import GPT
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.model_config import bind_model_config
from test_checkpoint_manager import make_tokenizer, small_config
from scripts.indexer_train import run


@pytest.mark.parametrize("replay",[False,True,"joint","sharded"])
def test_indexer_only(tmp_path, monkeypatch, replay):
    tok = make_tokenizer()
    cfg = replace(small_config(tok), dsa_top_k=None if replay == "joint" else 2, compute_dtype="float32")
    if replay == "sharded":
        cfg = replace(cfg, experts=4, expert_top_k=2)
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
    sys.argv.extend(["--validation", str(val), "--min-mass", "0.01", "--sparse-weight", "2"])
    if replay:
        (tmp_path/"past").write_text('{"text":"12345678"}')
        (tmp_path/"held").write_text('{"text":"87654321"}')
        cfg_path = tmp_path/"continual.json"
        cfg_path.write_text(json.dumps(dict(domains=dict(number=dict(train="past",validation="held")))))
        sys.argv.extend(["--continual-config",str(cfg_path)])
    if replay == "joint":
        sys.argv.extend(["--convert-top-k","2","--lm-weight","0.5"])
    if replay == "sharded":
        import subprocess
        sys.argv.extend(["--expert-parallel", "--lm-weight", "0.5"])
        subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone",
                        "--nproc-per-node=2","-m","scripts.indexer_train",*sys.argv[1:]],
                       check=True, timeout=150)
    else:
        run()
    trained, _, meta = build_model(dst, 2, torch.device("cpu"), "eval")
    if replay:
        assert meta["continual"]["updates"] == 2
    if replay in ("joint", "sharded"):
        assert trained.config.dsa_top_k == 2 and meta["indexer_lm_weight"] == .5
        assert not torch.equal(model.lm_head.weight, trained.lm_head.weight)
        return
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


def test_distance_observer_reports_sparse_teacher_support():
    from nanochat.attention.dsa import DeepSeekSparseAttention
    from nanochat.attention.indexer_loss import IndexTeacher

    cfg = replace(small_config(make_tokenizer()), dsa_top_k=2, compute_dtype="float32")
    layer = DeepSeekSparseAttention(cfg, 0)
    observer = IndexTeacher(distance_bounds=(1, 3))
    length = 6
    x = torch.randn(1, length, cfg.n_embd)
    q = k = torch.randn(1, length, cfg.n_head, cfg.attention_head_dim)
    observer(layer, x, q, k, torch.ones((1, length, length), dtype=torch.bool).tril())
    report = observer.summary()
    assert report["invalid_selected_keys"] == 0
    assert report["sparse_queries"] == 4
    assert sum(band["keys"] for band in report["sparse_teacher_distance"]) == 8
    assert sum(band["matched"] for band in report["sparse_teacher_distance"]) / 8 == report["sparse_recall"]


def test_indexer_lm_recompute(tmp_path, monkeypatch):
    """Eval-mode LM must release gathered K/V without changing the update."""
    import nanochat.attention.dsa as dsa

    tok = make_tokenizer()
    cfg = replace(small_config(tok), dsa_top_k=2, compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    src = tmp_path / "base"
    save_checkpoint(src, 1, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    data = tmp_path / "train.jsonl"
    data.write_text('{"text":"abcdefgh"}\n')
    recompute = dsa.recompute
    step = torch.optim.AdamW.step
    calls = []
    snapshots = []
    rng = torch.get_rng_state()

    def capture(optimizer, *args, **kwargs):
        result = step(optimizer, *args, **kwargs)
        tensors = []
        for p, state in optimizer.state.items():
            tensors.extend([p.detach().clone(), p.grad.detach().clone(), state["exp_avg"].clone(),
                            state["exp_avg_sq"].clone(), state["step"].clone()])
        snapshots.append(tensors)
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", capture)
    for enabled in (False, True):
        def observe(fn, *args):
            layer = fn.__self__
            assert not layer.training and layer.observer is None
            calls.append(enabled)
            return recompute(fn, *args) if enabled else fn(*args)

        monkeypatch.setattr(dsa, "recompute", observe)
        monkeypatch.setattr(sys, "argv", ["indexer", "--source-dir", str(src), "--source-step", "1",
                            "--device", "cpu", "--data", str(data), "--lm-weight", "0.2",
                            "--output-dir", str(tmp_path / str(enabled))])
        torch.set_rng_state(rng)
        run()
        snapshots[-1].append(torch.get_rng_state())

    assert calls.count(False) == calls.count(True) > 0
    before, after = snapshots
    assert before and len(before) == len(after)
    assert all(torch.isfinite(x).all() and torch.equal(x, y) for x, y in zip(before, after))
    assert any(torch.count_nonzero(g) for g in before[1:-1:5])
