from dataclasses import replace
from pathlib import Path

import pytest
import torch

from advanced_llm.config import Evaluation, Position, Recipe, Training, load, validate
from advanced_llm.checkpoint import read, publish, restore, save
from advanced_llm.experiment import make_optimizer, step
from advanced_llm.model import build
from advanced_llm.position import tables
from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.gpt import GPT
from nanochat.tokenizer import RustBPETokenizer

CONFIGS = Path(__file__).resolve().parents[1] / "configs/advanced_llm"


def small(index=1, **kwargs):
    r = load(CONFIGS / f"A{index}.json")
    m = replace(
        r.model,
        width=32,
        heads=4,
        hidden=64,
        context=96,
        vocab=512,
        gdn_chunk=32 if r.model.gdn_chunk else 0,
        **kwargs,
    )
    return validate(
        Recipe(m, Training(precision="float32", steps=4, warmup=1), evaluation=Evaluation(chunk=31))
    )


def data():
    rng = torch.Generator().manual_seed(3101)
    x = torch.randint(0, 512, (4, 2, 72), generator=rng)
    return x, x.roll(-1, -1)


@pytest.mark.parametrize(
    "invalid",
    [
        {"speeling": False},
        {"model": {"heads": True}},
        {"model": {"backend": "automatic"}},
        {"model": {"layers": ["gdn"]}},
        {"model": {"sparse_k": 64}},
        {"model": {"gdn_chunk": 32}},
        {"model": {"layers": ["dense", "dsa"], "sparse_k": 4}},
        {"model": {"layers": ["gdn", "qsa"], "sparse_k": 3, "gdn_chunk": 16}},
        {"model": {"experts": {"count": 2, "top_k": 2, "width": 64}}},
        {"model": {"experts": {"dtype": "bfloat16"}}},
        {"model": {"position": {"fraction": 0.333}}},
        {"model": {"position": {"factor": 2}}},
        {"model": {"position": {"mode": "yarn", "factor": 2}}},
        {"training": {"precision": "float16"}},
        {"training": {"lr": float("inf")}},
        {"training": {"world_size": 2}},
        {"training": {"stage": "sft"}},
        {"training": {"lr": float("nan")}},
        {"evaluation": {"long_tasks": True}},
        {"evaluation": {"max_new_tokens": 512}},
        {"data": {"tokenizer": "other"}},
    ],
)
def test_config_rejects_ignored_or_incompatible_knobs(invalid):
    with pytest.raises(ValueError):
        validate(invalid)


def test_duplicate_json_and_artifacts(tmp_path):
    p = tmp_path / "config.json"
    publish(p, b'{"model":{},"model":{}}')
    with pytest.raises(ValueError, match="Duplicate"):
        load(p)
    with pytest.raises(FileExistsError):
        publish(p, b"bad")
    assert p.read_bytes() == b'{"model":{},"model":{}}'


@pytest.mark.parametrize("index", range(9))
def test_architecture_train_reload_and_hybrid_cache(index, tmp_path):
    torch.manual_seed(37)
    r = small(index)
    net = build(r, "cpu")
    opt = make_optimizer(net)
    batch = data()
    steps = [step(net, opt, batch, j) for j in range(2)]
    assert all(s["gradient_before_clip"] > 0 and s["update_norm"] > 0 for s in steps)
    for block in net.transformer.h:
        assert block.attn.c_proj.weight.count_nonzero()
        for attr in ("index_q", "qkv", "c_q"):
            if hasattr(block.attn, attr):
                assert getattr(block.attn, attr).weight.grad.abs().max() > 0
    path, _ = save(tmp_path, net, opt, {"id": 1}, steps)
    clone = build(r, "cpu")
    other = make_optimizer(clone)
    assert restore(path, clone, other, {"id": 1}) == steps
    with pytest.raises(ValueError):
        restore(path, clone, other, {"id": 2})
    for j in (2, 3):
        step(net, opt, batch, j)
        step(clone, other, batch, j)
    for p, q in zip(net.parameters(), clone.parameters(), strict=True):
        assert torch.equal(p, q)
        if p in opt.state:
            for k, v in opt.state[p].items():
                assert torch.equal(v, other.state[q][k])
    net.eval()
    with torch.inference_mode():
        x = torch.arange(96)[None]
        ref = net(x)
        cache = net.new_cache()
        cache.k_cache.fill_(torch.nan)
        cache.v_cache.fill_(torch.inf)
        actual = torch.cat([net(part, kv_cache=cache) for part in x.split([31, 33, 31, 1], 1)], 1)
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-5)
        assert cache.get_pos() == 96
        with pytest.raises(ValueError):
            net(x[:, :1], kv_cache=cache)
        with pytest.raises(ValueError):
            net(torch.arange(97)[None])
        with pytest.raises(ValueError):
            net(x[:, :0])
        cache.reset()
        net(x[:, :31], kv_cache=cache)
        copy = net.new_cache(2)
        copy.prefill(cache)
        torch.testing.assert_close(
            net(x[:, 31:32].expand(2, -1), kv_cache=copy),
            ref[:, 31:32].expand(2, -1, -1),
            atol=2e-6,
            rtol=1e-5,
        )
        with pytest.raises(ValueError, match="another model"):
            clone.eval()(x[:, :1], kv_cache=cache)
        if net.state_layers:
            cache.hybrid.clear()
            with pytest.raises(ValueError, match="Missing"):
                net(x[:, :1], kv_cache=cache)
    path.with_suffix(".pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="integrity"):
        read(path)


def test_native_matches_unchanged_dense_gradients_and_update():
    r = small()
    torch.manual_seed(2)
    stable = GPT(r.base())
    stable.init_weights()
    stable.configure_attention_backend("cpu", "sdpa")
    torch.manual_seed(2)
    net = build(r, "cpu")
    x, y = data()
    for model in (net, stable):
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
        for j in range(2):
            opt.zero_grad()
            model(x[j], y[j]).backward()
            opt.step()
    for a, b in zip(net.parameters(), stable.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad) and torch.equal(a, b)


@pytest.mark.parametrize("mode", ["native", "nope", "linear", "ntk", "yarn", "alibi"])
def test_position_training_and_decode(mode):
    spec = Position(
        mode=mode,
        factor=2 if mode in {"linear", "ntk", "yarn"} else 1,
        original_length=32 if mode == "yarn" else 0,
    )
    r = small(position=spec)
    net = build(r, "cpu")
    step(net, make_optimizer(net), data(), 0)
    net.eval()
    x = torch.arange(80)[None]
    with torch.no_grad():
        cache = net.new_cache()
        net(x[:, :71], kv_cache=cache)
        torch.testing.assert_close(net(x[:, 71:], kv_cache=cache), net(x)[:, 71:], atol=2e-6, rtol=1e-5)


def test_partial_frequencies_and_no_rotation():
    c, s = tables(Position(base=10000, fraction=0.25), 3, 16, "cpu", torch.float32)
    assert c.shape == (1, 3, 1, 2)
    torch.testing.assert_close(s[0, 2, 0], torch.tensor([2.0, 0.02]).sin())
    c, s = tables(Position(mode="nope"), 31, 8, "cpu", torch.float32)
    assert (c == 1).all() and not s.any()


def test_masked_accumulation_and_dropout_resume(tmp_path):
    r = small(dropout=0.15)
    r = replace(r, training=replace(r.training, accumulation=2))
    net = build(r, "cpu")
    opt = make_optimizer(net)
    x, y = data()
    y[0].fill_(-1)
    log = step(net, opt, (x, y), 0)
    assert log["labels"] == y[1].numel()
    path, _ = save(tmp_path, net, opt, {}, [log])
    expected = step(net, opt, (x, y), 1)
    new = build(r, "cpu")
    other = make_optimizer(new)
    restore(path, new, other, {})
    assert step(new, other, (x, y), 1)["objective"] == expected["objective"]
    for p, q in zip(net.parameters(), new.parameters(), strict=True):
        assert torch.equal(p, q)
    before = [p.detach().clone() for p in net.parameters()]
    with pytest.raises(ValueError, match="Empty"):
        step(net, opt, (x, y.fill_(-1)), 1)
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before, strict=True))


def test_capacity_applied_per_training_microbatch():
    r = small(6)
    r = replace(r, model=replace(r.model, experts=replace(r.model.experts, capacity_factor=0.05)))
    net = build(r, "cpu")
    info = step(net, make_optimizer(net), data(), 0)
    for layer in info["routed"][0]:
        assert layer["dropped_assignments"] > 0
        assert sum(layer["requested"]) == 288
        assert max(layer["served"]) <= layer["capacity"]


@pytest.mark.parametrize("index", [1, 3, 5, 7])
def test_scheduler_and_prefix_reuse(index):
    tok = RustBPETokenizer.train_from_iterator((str(i) + "中文" for i in range(3000)), 512)
    net = build(small(index), "cpu")
    step(net, make_optimizer(net), data(), 0)
    net.eval()
    engine = Engine(net, tok, prefix_cache_bytes=2**20)
    queue = ContinuousBatch(engine, 2)
    ids = [30, 31, 32, 33, 34, 35]
    requests = [queue.submit(ids, 4) for _ in range(2)]
    results = {i: [] for i in requests}
    while queue.pending or queue.active:
        for event in queue.tick():
            results[event.request_id].append(event.token_id)
    for _ in range(2):
        steps = list(
            engine.generate_steps(
                ids, max_tokens=4, temperature=0, enable_tools=False, cache_scope="test", prefix_length=4
            )
        )
        assert all(outputs == [s.token_ids[0] for s in steps] for outputs in results.values())
    assert engine.prefix_cache.hits == 1
