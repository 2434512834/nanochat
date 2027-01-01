"""A cache can only continue on the model revision that wrote its prefix."""
import pytest
import torch

from nanochat.continuous_batch import _gather_cache, _scatter_cache
from nanochat.engine import Engine, KVCache
from nanochat.gpt import GPT, GPTConfig


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _model(device):
    net = GPT(GPTConfig(n_layer=1, n_embd=32, n_head=4, n_kv_head=2, vocab_size=64,
                        sequence_len=8, window_pattern="L", compute_dtype="float32")).to(device)
    net.init_weights()
    net.configure_attention_backend(device, "sdpa")
    torch.nn.init.normal_(net.transformer.h[0].attn.c_proj.weight, std=0.1)
    return net.eval()


@pytest.mark.parametrize("case", ["switch", "load", "parent", "subtree", "leaf", "batch", "train", "init"])
@torch.no_grad()
def test_cache_owner_and_reset(device, case):
    torch.manual_seed(928)

    def cache(rows=1):
        return KVCache(rows, 2, 8, 8, 1, device, torch.float32)

    first, other = _model(device), _model(device)
    prompt = torch.tensor([[3, 4, 5, 6]], device=device)
    source, second, copy = cache(), cache(), cache()
    first(prompt[:, :3], kv_cache=source)
    other(prompt[:, :3], kv_cache=second)
    copy.prefill(source)
    torch.testing.assert_close(first(prompt[:, 3:], kv_cache=source), first(prompt)[:, 3:])
    if case == "batch":
        with pytest.raises(ValueError, match="different models"):
            _gather_cache(cache(2), [copy, second], 3)
        return

    if case == "load":
        first.load_state_dict(other.state_dict())
    elif case == "subtree":
        first.transformer.load_state_dict(other.transformer.state_dict())
    elif case == "leaf":
        first.transformer.wte.load_state_dict(other.transformer.wte.state_dict())
    elif case == "parent":
        torch.nn.Sequential(first).load_state_dict(torch.nn.Sequential(other).state_dict())
    elif case == "train":
        first.train().eval()
    elif case == "init":
        first.init_weights()

    target = other if case == "switch" else first
    # A late rejection could leave the unpublished suffix corrupted.
    previous_keys, previous_values = copy.k_cache.clone(), copy.v_cache.clone()
    owner = copy.state_owner
    with pytest.raises(ValueError, match="another model"):
        target(prompt[:, 3:], kv_cache=copy)
    assert copy.get_pos() == 3
    assert copy.state_owner is owner
    torch.testing.assert_close(copy.k_cache, previous_keys, atol=0, rtol=0)
    torch.testing.assert_close(copy.v_cache, previous_values, atol=0, rtol=0)
    copy.reset()
    assert copy.state_owner is None
    torch.testing.assert_close(target(prompt, kv_cache=copy), target(prompt))


@pytest.mark.parametrize("change", ["train", "load", "parent", "subtree", "init"])
def test_engine_retires_stale_prefix(device, change):
    from test_engine import ByteTokenizer

    model = _model(device)
    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=65536)

    def generate():
        return engine.generate_batch([1, 2, 3, 4], cache_scope="test", temperature=0,
                                     max_tokens=2, num_samples=1, enable_tools=False)

    baseline = generate()
    assert generate() == baseline
    assert engine.prefix_cache.hits == 1
    if change == "train":
        model.train().eval()
    elif change == "load":
        model.load_state_dict(_model(device).state_dict())
    elif change == "subtree":
        model.transformer.load_state_dict(_model(device).transformer.state_dict())
    elif change == "parent":
        torch.nn.Sequential(model).load_state_dict(torch.nn.Sequential(_model(device)).state_dict())
    else:
        model.init_weights()
    updated = generate()
    if change == "train":
        assert updated == baseline
    assert engine.prefix_cache.hits == 1
    assert engine.prefix_cache.misses == 2
    assert generate() == updated
    assert engine.prefix_cache.hits == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefix_snapshots_are_scoped_to_cuda_streams():
    from test_engine import ByteTokenizer

    model = _model("cuda")
    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=65536)
    options = dict(cache_scope="test", temperature=0, max_tokens=2, enable_tools=False)
    prompt = [1, 2, 3, 4]
    expected = engine.generate_batch(prompt, **options)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert engine.generate_batch(prompt, **options) == expected
        assert engine.generate_batch(prompt, **options) == expected
    torch.cuda.current_stream().wait_stream(stream)
    assert engine.generate_batch(prompt, **options) == expected
    stats = engine.prefix_cache.stats()
    assert stats["miss_reasons"] == {"empty": 1, "namespace_mismatch": 1}
    assert stats["hits"] == 2


@pytest.mark.parametrize("partial", [False, True], ids=["complete", "partial-failure"])
def test_engine_rejects_subtree_reload_during_generation(device, partial):
    from test_engine import ByteTokenizer

    torch.manual_seed(928)
    model, replacement = _model(device), _model(device)
    engine = Engine(model, ByteTokenizer())
    prompt = [3, 4, 5, 6]
    options = dict(temperature=0, enable_tools=False, stop_on_terminal=False)
    steps = engine.generate_steps(prompt, max_tokens=2, **options)
    first = next(steps).token_ids[0]

    subtree = model.transformer
    state = replacement.transformer.state_dict()
    assert not torch.equal(subtree.wte.weight, state["wte.weight"])
    if partial:
        # A strict load can fail after copying earlier parameters.
        del state["h.0.attn.c_q.weight"]
        with pytest.raises(RuntimeError, match="Missing key"):
            subtree.load_state_dict(state)
    else:
        subtree.load_state_dict(state)
    assert torch.equal(subtree.wte.weight, state["wte.weight"])
    with pytest.raises(ValueError, match="another model"):
        next(steps)

    # A fresh prefill at the same token boundary must remain usable.
    prefix = [*prompt, first]
    fresh = next(engine.generate_steps(prefix, max_tokens=1, **options))
    assert fresh.token_ids == list(model.generate(prefix, 1, temperature=0))


@torch.no_grad()
def test_batch_scatter_preserves_revision_across_reload(device):
    model = _model(device)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device=device)

    def cache(rows=1):
        return KVCache(rows, 2, 8, 8, 1, device, torch.float32)

    batch = cache(2)
    model(ids[:, :2], kv_cache=batch, logits_mode="none")
    rows = [cache(), cache()]
    for i, row in enumerate(rows):
        _scatter_cache(batch, i, row, 0, 2)
    joined = cache(2)
    _gather_cache(joined, rows, 2)
    torch.testing.assert_close(model(ids[:, 2:], kv_cache=joined), model(ids)[:, 2:])

    # Identical weights still belong to a new revision after a reload.
    model.load_state_dict(model.state_dict())
    fresh = cache()
    model(ids[:1, :2], kv_cache=fresh)
    with pytest.raises(ValueError, match="different models"):
        _gather_cache(cache(2), [fresh, rows[1]], 2)
    with pytest.raises(ValueError, match="another model"):
        model(ids[1:, 2:], kv_cache=rows[1])
