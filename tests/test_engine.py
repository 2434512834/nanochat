"""
Test Engine class. Example run:

python -m pytest tests/test_engine.py -v
"""

import pytest
import torch
import nanochat.engine as engine_module
from nanochat.assistant_response import AssistantResponseParser, parse_generation_metadata
from nanochat.engine import KVCache, Engine
from dataclasses import dataclass


# -----------------------------------------------------------------------------
# Mock classes for testing Engine without loading a real model

@dataclass
class MockConfig:
    """Minimal config for Engine tests."""
    n_kv_head: int = 4
    n_head: int = 4
    n_embd: int = 64
    n_layer: int = 2
    sequence_len: int = 128


class MockModel:
    """
    Mock model that returns uniform logits over the vocab.
    This ensures that with temperature > 0, different samples should
    (with very high probability) produce different tokens.
    """
    def __init__(self, vocab_size=262):  # 256 bytes + 6 special tokens
        self.vocab_size = vocab_size
        self.config = MockConfig()
        self._device = torch.device("cpu")

    def get_device(self):
        return self._device

    def forward(self, ids, kv_cache=None, logits_mode="all"):
        """Return uniform logits so sampling is spread across vocab."""
        B, T = ids.shape
        # With FA3, flash_attn_with_kvcache updates cache in-place and we advance position
        if kv_cache is not None:
            kv_cache.advance(T)
        # Uniform logits -> equal probability for all tokens
        logits = torch.zeros(B, T, self.vocab_size)
        return logits[:, -1:, :] if logits_mode == "last" else logits


class CountingModel(MockModel):
    """Deterministic model for checking streaming decode and cache use."""

    def __init__(self, next_token=65, sequence_len=128):
        super().__init__()
        self.next_token = next_token
        self.config.sequence_len = sequence_len
        self.forward_lengths = []

    def forward(self, ids, kv_cache=None, logits_mode="all"):
        B, T = ids.shape
        self.forward_lengths.append(T)
        if kv_cache is not None:
            kv_cache.advance(T)
        logits = torch.full((B, T, self.vocab_size), -100.0)
        logits[..., self.next_token] = 100.0
        return logits[:, -1:, :] if logits_mode == "last" else logits


class ByteTokenizer:
    """
    Simple byte-level tokenizer for testing.
    Tokens 0-255 are raw bytes, 256+ are special tokens.
    """
    def __init__(self):
        # Special tokens start at 256
        self._special_tokens = {
            "<|python_start|>": 256,
            "<|python_end|>": 257,
            "<|output_start|>": 258,
            "<|output_end|>": 259,
            "<|assistant_end|>": 260,
            "<|bos|>": 261,
        }
        self._bos = 261

    def encode_special(self, s):
        return self._special_tokens[s]

    def get_bos_token_id(self):
        return self._bos

    def encode(self, s, prepend=None):
        tokens = list(s.encode("utf-8"))  # bytes 0-255
        if prepend is not None:
            tokens = [prepend] + tokens
        return tokens

    def decode(self, tokens):
        # Filter out special tokens before decoding
        byte_tokens = [t for t in tokens if t < 256]
        return bytes(byte_tokens).decode("utf-8", errors="replace")

@pytest.mark.parametrize("prompt", ["2+3", "extract a73b", "reverse 123", "copy 042", "uppercase cat", "double 2 then add 1"])
@pytest.mark.parametrize("pure", [True, False])
def test_pure_llm_provenance(prompt, pure, monkeypatch):
    import nanochat.engine as module
    script = [256, *b"2+3", 257, 88, 260]

    class Probe(CountingModel):
        def forward(self, ids, kv_cache=None, logits_mode="all"):
            token = script[min(len(self.forward_lengths), len(script)-1)]
            self.forward_lengths.append(ids.shape[1])
            kv_cache.advance(ids.shape[1])
            logits = torch.full((*ids.shape, self.vocab_size), -100.0)
            logits[..., token] = 100.0
            return logits[:, -1:, :]

    if pure:
        monkeypatch.setattr(module, "_advance_calculator", lambda *a, **kw: pytest.fail("tool entered"))
    steps = list(Engine(Probe(), ByteTokenizer()).generate_steps(
        [261, *prompt.encode()], temperature=0, max_tokens=16, enable_tools=True, pure_llm_mode=pure))
    forced = [s.token_ids[0] for s in steps if not s.token_masks[0]]
    assert forced == ([] if pure else [258, 53, 259])
    if pure:
        assert [s.token_ids[0] for s in steps] == script
        assert not any(s.tool_events for s in steps)


def test_kv_cache_basic():
    """Test basic KVCache functionality for FA3."""
    batch_size = 2
    num_heads = 3
    seq_len = 64
    head_dim = 5
    num_layers = 6

    kv_cache = KVCache(
        batch_size=batch_size,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        num_layers=num_layers,
        device="cpu",
        dtype=torch.float32,
    )

    # Check initial state
    assert kv_cache.get_pos() == 0
    assert kv_cache.k_cache.shape == (num_layers, batch_size, seq_len, num_heads, head_dim)
    assert kv_cache.v_cache.shape == (num_layers, batch_size, seq_len, num_heads, head_dim)

    # Test advance
    kv_cache.advance(10)
    assert kv_cache.get_pos() == 10

    kv_cache.advance(5)
    assert kv_cache.get_pos() == 15

    # Test reset
    kv_cache.reset()
    assert kv_cache.get_pos() == 0

    # Test get_layer_cache returns correct views
    k_layer0, v_layer0 = kv_cache.get_layer_cache(0)
    assert k_layer0.shape == (batch_size, seq_len, num_heads, head_dim)
    assert v_layer0.shape == (batch_size, seq_len, num_heads, head_dim)


def test_kv_cache_prefill():
    """Test KVCache.prefill() copies data correctly."""
    batch_size = 1
    num_heads = 4
    head_dim = 8
    num_layers = 2

    # Create source cache and advance it
    src_cache = KVCache(
        batch_size=batch_size, num_heads=num_heads, seq_len=32,
        head_dim=head_dim, num_layers=num_layers, device="cpu", dtype=torch.float32,
    )
    # Write some data to source cache
    src_cache.k_cache[0, 0, :16, :, :] = 1.0
    src_cache.v_cache[0, 0, :16, :, :] = 2.0
    src_cache.advance(16)

    # Create destination cache with larger seq_len
    dst_cache = KVCache(
        batch_size=batch_size, num_heads=num_heads, seq_len=64,
        head_dim=head_dim, num_layers=num_layers, device="cpu", dtype=torch.float32,
    )

    # Prefill
    dst_cache.prefill(src_cache)

    # Check position was copied
    assert dst_cache.get_pos() == 16

    # Check data was copied
    assert (dst_cache.k_cache[0, 0, :16, :, :] == 1.0).all()
    assert (dst_cache.v_cache[0, 0, :16, :, :] == 2.0).all()


@pytest.mark.parametrize("num_tokens", [-1, 1.5, "1", True, 5])
def test_kv_cache_advance_rejects_invalid_input_without_mutation(num_tokens):
    cache = KVCache(1, 2, 4, 8, 2, "cpu", torch.float32)
    cache.advance(1)
    before = cache.cache_seqlens.clone()

    with pytest.raises((TypeError, ValueError)):
        cache.advance(num_tokens)

    torch.testing.assert_close(cache.cache_seqlens, before)


@pytest.mark.parametrize("invalid_pos", [-1, 5])
def test_kv_cache_advance_rejects_invalid_current_position(invalid_pos):
    cache = KVCache(1, 2, 4, 8, 2, "cpu", torch.float32)
    cache.cache_seqlens.fill_(invalid_pos)
    before = cache.cache_seqlens.clone()

    with pytest.raises((TypeError, ValueError)):
        cache.advance(0)

    torch.testing.assert_close(cache.cache_seqlens, before)


@pytest.mark.parametrize("fault, dst_batch", [
    ("smear_batch_mismatch", 3),
    ("short_value_cache", 1),
])
def test_kv_cache_prefill_validates_all_source_state_before_copy(fault, dst_batch):
    src = KVCache(1, 2, 4, 8, 2, "cpu", torch.float32)
    dst = KVCache(dst_batch, 2, 6, 8, 2, "cpu", torch.float32)
    src.advance(2)
    src.k_cache.fill_(1.0)
    src.v_cache.fill_(2.0)
    if fault == "smear_batch_mismatch":
        src.prev_embedding = torch.ones(2, 1, 16)
    else:
        src.v_cache = src.v_cache[:, :, :1]

    dst.k_cache.fill_(3.0)
    dst.v_cache.fill_(4.0)
    before_k, before_v = dst.k_cache.clone(), dst.v_cache.clone()
    before_pos = dst.cache_seqlens.clone()

    with pytest.raises((AssertionError, RuntimeError, TypeError, ValueError)):
        dst.prefill(src)

    torch.testing.assert_close(dst.k_cache, before_k)
    torch.testing.assert_close(dst.v_cache, before_v)
    torch.testing.assert_close(dst.cache_seqlens, before_pos)
    assert dst.prev_embedding is None


def test_kv_cache_prefill_expands_smear_state():
    src = KVCache(1, 2, 4, 8, 2, "cpu", torch.float32)
    dst = KVCache(3, 2, 6, 8, 2, "cpu", torch.float32)
    src.advance(2)
    src.prev_embedding = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16)

    dst.prefill(src)

    assert dst.prev_embedding.shape == (3, 1, 16)
    torch.testing.assert_close(dst.prev_embedding, src.prev_embedding.expand(3, -1, -1))
    assert dst.prev_embedding.data_ptr() != src.prev_embedding.data_ptr()


def test_multi_sample_first_token_diversity():
    """
    Test that when generating multiple samples, each sample gets an independently
    sampled first token (not a broadcast of the same token to all rows).

    Previously, the first token after prefill was sampled once and broadcast to all
    rows, causing all samples to start identically. The fix expands the prefill logits
    to num_samples and samples independently for each row.

    With uniform logits over 262 tokens and 16 samples, the probability that all
    samples independently pick the same token is (1/262)^15 ≈ 10^-36. So if they're
    all identical, it indicates tokens are being broadcast instead of independently sampled.
    """
    model = MockModel(vocab_size=262)
    tokenizer = ByteTokenizer()
    engine = Engine(model, tokenizer)

    # Generate 16 samples with temperature=1.0 (stochastic sampling)
    prompt_tokens = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"
    num_samples = 16

    # Collect the first generated token from each sample
    first_tokens = []
    gen = engine.generate_steps(
        prompt_tokens,
        num_samples=num_samples,
        max_tokens=1,  # We only need the first token
        temperature=1.0,
        seed=42,
    )
    for step in gen:
        first_tokens = step.token_ids  # This is the first (and only) yield

    # With uniform distribution and 16 samples, they should NOT all be identical
    # If they are all identical, the bug exists (broadcasting instead of sampling)
    unique_tokens = set(first_tokens)
    assert len(unique_tokens) > 1, (
        f"All {num_samples} samples got the same first token ({first_tokens[0]}). "
        f"With uniform logits, this is statistically impossible (~10^-36 probability) "
        f"unless tokens are being broadcast instead of independently sampled."
    )


def test_seed_reproducibility():
    """Same seed must produce identical output."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"

    for seed in [1, 42, 123, 999]:
        r1, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        r2, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        r3, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        assert r1 == r2 == r3, "Same seed must produce identical output for the same prompt."


def test_temperature_zero_determinism():
    """Temperature=0 is deterministic regardless of seed."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    r1, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=1)
    r2, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=42)
    r3, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=123)
    assert r1 == r2 == r3, "Temperature=0 must result in the same output for the same prompt regardless of seed."


def test_max_tokens_respected():
    """Generation stops at max_tokens limit."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    for max_tokens in [1, 4, 16, 64]:
        results, _ = engine.generate_batch(prompt, max_tokens=max_tokens)
        num_generated_tokens = len(results[0]) - len(prompt)
        assert num_generated_tokens <= max_tokens, f"Generated {num_generated_tokens} tokens, expected max_tokens={max_tokens} or less."


def test_zero_tokens_skips_cache_allocation_and_forward(monkeypatch):
    model = CountingModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72]

    def fail_if_allocated(*args, **kwargs):
        raise AssertionError("max_tokens=0 must not allocate a KV cache")

    monkeypatch.setattr("nanochat.engine.KVCache", fail_if_allocated)
    assert list(engine.generate_steps(prompt, max_tokens=0)) == []
    assert model.forward_lengths == []
    assert engine.generate_batch(prompt, max_tokens=0) == ([prompt], [[0, 0]])
    assert model.forward_lengths == []


def test_explicit_generation_budget_rejected_before_cache_or_forward(monkeypatch):
    model = CountingModel(sequence_len=4)
    engine = Engine(model, ByteTokenizer())

    def fail_if_allocated(*args, **kwargs):
        raise AssertionError("oversized request must not allocate a KV cache")

    monkeypatch.setattr("nanochat.engine.KVCache", fail_if_allocated)
    with pytest.raises(ValueError, match="above context limit"):
        list(engine.generate_steps([261, 72, 73], max_tokens=2))
    assert model.forward_lengths == []


def test_zero_budget_oversized_prompt_is_rejected_before_forward():
    model = CountingModel(sequence_len=2)
    engine = Engine(model, ByteTokenizer())
    with pytest.raises(ValueError, match="above context limit"):
        list(engine.generate_steps([261, 72, 73], max_tokens=0))
    assert model.forward_lengths == []


@pytest.mark.parametrize(
    ("max_tokens", "next_token", "expected_lengths"),
    [
        (1, 65, [2]),
        (4, 65, [2, 1, 1, 1]),
        (4, 260, [2]),
    ],
)
def test_stream_exhaustion_does_not_decode_after_last_token(max_tokens, next_token, expected_lengths):
    model = CountingModel(next_token=next_token)
    engine = Engine(model, ByteTokenizer())

    columns = list(engine.generate_steps([261, 72], max_tokens=max_tokens, temperature=0.0))

    assert len(columns) == (1 if next_token == 260 else max_tokens)
    assert model.forward_lengths == expected_lengths


def test_default_generation_budget_stops_unterminated_stream():
    model = CountingModel(sequence_len=5)
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72]

    columns = list(engine.generate_steps(prompt, max_tokens=None, temperature=0.0))

    assert [step.token_ids for step in columns] == [[65], [65], [65]]
    assert model.forward_lengths == [2, 1, 1]


def test_default_generation_budget_rejects_full_prompt_without_forward():
    model = CountingModel(sequence_len=2)
    engine = Engine(model, ByteTokenizer())

    with pytest.raises(ValueError):
        list(engine.generate_steps([261, 72], max_tokens=None, temperature=0.0))

    assert model.forward_lengths == []


@pytest.mark.parametrize("budget,ids,masks,status,event_index", [
    (3, [256, 49, 257], [1, 1, 1], "budget_exceeded", 2),
    (4, [256, 49, 257, 65], [1, 1, 1, 1], "budget_exceeded", 2),
    (6, [256, 49, 257, 258, 49, 259], [1, 1, 1, 0, 0, 0], "success", 5),
])
def test_tool_output_is_complete_and_counts_toward_generation_budget(budget, ids, masks, status, event_index):
    class ScriptedModel(CountingModel):
        def forward(self, ids, kv_cache=None, logits_mode="all"):
            B, T = ids.shape
            next_token = [256, 49, 257, 65][min(len(self.forward_lengths), 3)]
            self.forward_lengths.append(T)
            kv_cache.advance(T)
            logits = torch.full((B, T, self.vocab_size), -100.0)
            logits[..., next_token] = 100.0
            return logits[:, -1:, :] if logits_mode == "last" else logits

    model = ScriptedModel()
    engine = Engine(model, ByteTokenizer())

    columns = list(engine.generate_steps([261, 72], max_tokens=budget, temperature=0.0))

    assert [step.token_ids[0] for step in columns] == ids
    assert [step.token_masks[0] for step in columns] == masks
    assert model.forward_lengths == [2] + [1] * (budget - 1)
    events = [(index, step.tool_events[0]) for index, step in enumerate(columns) if step.tool_events]
    (index, event), = events
    assert index == event.token_index == event_index
    assert event.status == status and event.complete == (status == "success")
    assert event.expression_token_ids == (49,)
    assert event.result_token_ids == ((49,) if status == "success" else ())


@pytest.mark.parametrize("expression", [[49, 47, 48], [256, 49], [258, 49]])
def test_tool_failure_does_not_inject_output_or_stop_generation(expression):
    scripted = [256, *expression, 257, 65, 260]

    class ScriptedModel(CountingModel):
        def forward(self, ids, kv_cache=None, logits_mode="all"):
            self.next_token = scripted[len(self.forward_lengths)]
            return super().forward(ids, kv_cache=kv_cache, logits_mode=logits_mode)

    tokens, masks, metadata = Engine(ScriptedModel(), ByteTokenizer()).generate_batch(
        [261, 72], max_tokens=16, temperature=0.0, return_metadata=True,
    )
    assert tokens[0][2:] == scripted[:-1]
    assert masks[0][2:] == [1] * (len(scripted) - 1)
    assert metadata[0]["finish_reason"] == "eos"
    event, = metadata[0]["tool_events"]
    assert event["status"] == "error"
    assert event["complete"] is True


def test_engine_tool_events_preserve_each_candidates_raw_sample_metadata(monkeypatch):
    scripted = ([256, 256], [49, 50], [257, 51], [260], [65], [260])
    tokenizer = ByteTokenizer()

    def run(batch):
        draws = iter(scripted)

        def draw(logits, *args):
            ids = next(draws)
            assert logits.size(0) == len(ids)
            return torch.tensor(ids, dtype=torch.long, device=logits.device).unsqueeze(1)

        monkeypatch.setattr(engine_module, "_sample_next_token", draw)
        engine = Engine(CountingModel(), tokenizer)
        prompt = [261, 72]
        return (engine.generate_batch(prompt, 2, max_tokens=8, return_metadata=True)
                if batch else list(engine.generate_steps(prompt, 2, max_tokens=8)))

    steps = run(False)
    _, _, metadata = run(True)
    for row in range(2):
        parser = AssistantResponseParser(tokenizer, row=row)
        for step in steps:
            parser.feed(step)
        parser.close()
        assert parser.response == parse_generation_metadata(metadata[row], tokenizer)

    first = parse_generation_metadata(metadata[0], tokenizer)
    assert first.content == "A"
    assert first.terminal_token_id == 260
    assert first.history_token_ids == (256, 49, 257, 258, 49, 259, 65)
    assert first.sample_masks == (1, 1, 1, 0, 0, 0, 1, 1)
    event, = first.tool_results
    assert (event.status, event.complete, event.result_token_ids) == ("success", True, (49,))

    second = parse_generation_metadata(metadata[1], tokenizer)
    assert second.content == ""
    assert second.terminal_token_id == 260
    assert second.history_token_ids == (256, 50, 51)
    assert second.sample_masks == (1, 1, 1, 1)
    event, = second.tool_results
    assert (event.status, event.complete, event.expression_token_ids) == ("incomplete", False, (50, 51))


def test_num_samples_count():
    """num_samples=N produces exactly N sequences."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    for num_samples in [1, 4, 16, 64]:
        results, _ = engine.generate_batch(prompt, num_samples=num_samples, max_tokens=3)
        assert len(results) == num_samples, f"Expected {num_samples} sequences from {num_samples} samples, got {len(results)}"


def test_different_seeds_introduce_variation_when_temperature_nonzero():
    """With temperature > 0, different seeds should introduce sampling variation."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"

    outputs = set()

    for seed in [1, 42, 123, 999, 1000, 1001, 1002, 1003, 1004, 1005]:
        results, _ = engine.generate_batch(
            prompt,
            temperature=1.0,
            max_tokens=5,
            seed=seed,
        )
        outputs.add(tuple(results[0]))

    # Sanity check: sampling actually introduces variation
    assert len(outputs) > 1, "All seeds produced the same output which is statistically highly improbable."


def test_all_candidates_end_on_first_token_without_decode_cache(monkeypatch):
    allocations = []

    class TrackingCache(KVCache):
        def __init__(self, *args, **kwargs):
            allocations.append((kwargs["batch_size"], kwargs["seq_len"]))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(engine_module, "KVCache", TrackingCache)
    model = CountingModel(next_token=260)
    steps = list(Engine(model, ByteTokenizer()).generate_steps(
        [261, 72], num_samples=3, max_tokens=4, temperature=0.0,
    ))

    assert allocations == [(1, 2)]
    assert model.forward_lengths == [2]
    assert len(steps) == 1
    assert steps[0].token_ids == [260, 260, 260]
    assert steps[0].active_mask == [True, True, True]
    assert steps[0].next_active == [False, False, False]
    assert steps[0].finish_reason == ["eos", "eos", "eos"]
    assert steps[0].generated_count == [1, 1, 1]


def test_generate_batch_fixed_mode_does_not_treat_terminal_ids_as_stop():
    model = CountingModel(next_token=260)
    results, masks = Engine(model, ByteTokenizer()).generate_batch(
        [261, 72], num_samples=2, max_tokens=3, temperature=0.0,
        stop_on_terminal=False, enable_tools=False,
    )

    assert results == [[261, 72, 260, 260, 260]] * 2
    assert masks == [[0, 0, 1, 1, 1]] * 2
    assert model.forward_lengths == [2, 1, 1]


def test_early_ended_candidate_freezes_while_other_continues(monkeypatch):
    states = []

    class TrackingState(engine_module.RowState):
        def __init__(self, current_tokens=None):
            super().__init__(current_tokens)
            states.append(self)

    draws = iter(([260, 65], [66]))

    def scripted_sample(logits, *args, **kwargs):
        tokens = next(draws)
        assert logits.size(0) == len(tokens)
        return torch.tensor(tokens, dtype=torch.long, device=logits.device).unsqueeze(1)

    monkeypatch.setattr(engine_module, "RowState", TrackingState)
    monkeypatch.setattr(engine_module, "_sample_next_token", scripted_sample)
    model = CountingModel()
    steps = list(Engine(model, ByteTokenizer()).generate_steps(
        [261, 72], num_samples=2, max_tokens=2,
    ))

    assert [step.active_mask for step in steps] == [[True, True], [False, True]]
    assert [step.next_active for step in steps] == [[False, True], [False, False]]
    assert [step.finish_reason for step in steps] == [["eos", None], [None, "length"]]
    assert [step.generated_count for step in steps] == [[1, 1], [1, 2]]
    assert states[0].current_tokens == [261, 72, 260]
    assert states[1].current_tokens == [261, 72, 65, 66]
    assert model.forward_lengths == [2, 1]


def test_all_candidates_reach_length_without_extra_forward():
    model = CountingModel(next_token=65)
    steps = list(Engine(model, ByteTokenizer()).generate_steps(
        [261, 72], num_samples=3, max_tokens=3, temperature=0.0,
    ))

    assert len(steps) == 3
    assert model.forward_lengths == [2, 1, 1]
    assert steps[-1].active_mask == [True, True, True]
    assert steps[-1].next_active == [False, False, False]
    assert steps[-1].finish_reason == ["length"] * 3
    assert steps[-1].generated_count == [3] * 3


def test_forced_terminal_in_one_candidate_does_not_end_other(monkeypatch):
    states = []

    class ForcedFirstState(engine_module.RowState):
        def __init__(self, current_tokens=None):
            super().__init__(current_tokens)
            if not states:
                self.forced_tokens.append(260)
            states.append(self)

    draws = iter(([65], [66]))

    def scripted_sample(logits, *args, **kwargs):
        tokens = next(draws)
        assert logits.size(0) == len(tokens)
        return torch.tensor(tokens, dtype=torch.long, device=logits.device).unsqueeze(1)

    monkeypatch.setattr(engine_module, "RowState", ForcedFirstState)
    monkeypatch.setattr(engine_module, "_sample_next_token", scripted_sample)
    steps = list(Engine(CountingModel(), ByteTokenizer()).generate_steps(
        [261, 72], num_samples=2, max_tokens=2,
    ))

    assert steps[0].token_ids == [260, 65]
    assert steps[0].token_masks == [0, 1]
    assert steps[0].active_mask == [True, True]
    assert steps[0].finish_reason == ["eos", None]
    assert steps[1].active_mask == [False, True]
    assert steps[1].token_ids[1] == 66
    assert steps[1].finish_reason == [None, "length"]
    assert states[0].current_tokens == [261, 72, 260]


def test_single_sample_reuses_one_cache_and_prefill_observer_runs_once(monkeypatch):
    allocations = []

    class TrackingCache(KVCache):
        def __init__(self, *args, **kwargs):
            allocations.append((kwargs["batch_size"], kwargs["seq_len"]))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(engine_module, "KVCache", TrackingCache)
    observer_calls = []

    def observe(run_forward):
        observer_calls.append(1)
        return run_forward()

    steps = list(Engine(CountingModel(), ByteTokenizer()).generate_steps(
        [261, 72], max_tokens=3, temperature=0.0, prefill_observer=observe,
    ))

    assert len(steps) == 3
    assert allocations == [(1, 4)]  # P + G - 1
    assert observer_calls == [1]


def test_top_k_keeps_all_cutoff_ties(monkeypatch):
    logits = torch.tensor([[5., 4., 3., 4., 4.], [1., -torch.inf, -torch.inf, -torch.inf, -torch.inf]])
    captured = []
    original = torch.multinomial

    def sample(probs, *args, **kwargs):
        captured.append(probs)
        return original(probs, *args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", sample)
    engine_module.sample_next_token(logits, None, top_k=2)
    engine_module.sample_next_token(torch.ones(1, 5), None, top_k=1)
    expected = logits.clone()
    expected[0, 2] = -torch.inf
    torch.testing.assert_close(captured[0], expected.softmax(-1))
    torch.testing.assert_close(captured[1], torch.full((1, 5), 0.2))


def test_generation_validates_sampling_once(monkeypatch):
    calls = []
    validate = engine_module.validate_sampling_config

    def checked(temperature, top_k):
        calls.append((temperature, top_k))
        return validate(temperature, top_k)

    monkeypatch.setattr(engine_module, "validate_sampling_config", checked)
    engine = Engine(CountingModel(), ByteTokenizer())
    steps = list(engine.generate_steps([261, 72], max_tokens=4, temperature=0.7, top_k=3,
                                       stop_on_terminal=False, enable_tools=False))
    assert len(steps) == 4
    assert calls == [(0.7, 3)]


@pytest.mark.parametrize("top_k", [None, 0, 1, 2, 4, 100])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_greedy_sampling_skips_top_k_without_changing_ties_or_rng(monkeypatch, top_k, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    logits = torch.tensor([[2., 5., 5., -torch.inf, 1.],
                           [-torch.inf, -torch.inf, 4., 4., -torch.inf],
                           [0., -torch.inf, 0., -torch.inf, 0.]], device=device)
    # The fast path must also handle noncontiguous model output views.
    logits = logits.repeat_interleave(2, dim=-1)[:, ::2]
    rng = torch.Generator(device=device).manual_seed(19)
    original_state = rng.get_state().clone()
    monkeypatch.setattr(engine_module.torch, "topk",
                        lambda *args, **kwargs: pytest.fail("greedy sampling sorted top-k candidates"))
    monkeypatch.setattr(engine_module.torch, "multinomial",
                        lambda *args, **kwargs: pytest.fail("greedy sampling consumed the RNG"))
    result = engine_module.sample_next_token(logits, rng, 0.0, top_k)
    assert torch.equal(result, torch.tensor([[1], [2], [0]], device=device))
    assert torch.equal(rng.get_state(), original_state)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stochastic_top_k_keeps_seeded_ties_and_masked_candidates(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    logits = torch.tensor([[2., 1., 1., -torch.inf, 0.],
                           [-torch.inf, 3., -torch.inf, 3., -1.],
                           [1., -torch.inf, -torch.inf, -torch.inf, -torch.inf]], device=device)
    # Both tokens tied for second place in row zero remain eligible.
    candidate_logits = logits.clone()
    candidate_logits[:, 4] = -torch.inf
    probabilities = torch.softmax((candidate_logits - candidate_logits.max(-1, keepdim=True).values) / 0.6, -1)
    expected = torch.multinomial(
        probabilities, 1, generator=torch.Generator(device=device).manual_seed(29),
    )
    result = engine_module.sample_next_token(
        logits, torch.Generator(device=device).manual_seed(29), 0.6, 2,
    )
    assert torch.equal(result, expected)


@pytest.mark.parametrize("temperature,top_k", [
    (float("nan"), None), (float("inf"), None), (-1.0, None),
    (True, None), (1.0, -1), (1.0, 1.5), (0.0, -1), (0.0, 1.5), (0.0, True),
])
def test_invalid_sampling_config_rejected_before_model_forward(temperature, top_k):
    model = CountingModel()
    with pytest.raises((TypeError, ValueError)):
        list(Engine(model, ByteTokenizer()).generate_steps(
            [261, 72], max_tokens=1, temperature=temperature, top_k=top_k,
        ))
    assert model.forward_lengths == []


@pytest.mark.parametrize("values", [
    [[0.0, float("nan")]],
    [[0.0, float("inf")]],
    [[-torch.inf, -torch.inf]],
    [[1., 0.], [-torch.inf, -torch.inf]],
])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nonfinite_or_all_masked_sampling_logits_fail(values, temperature, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    logits = torch.tensor(values, device=device)
    with pytest.raises(ValueError):
        engine_module.sample_next_token(logits, torch.Generator(device=device), temperature, 1)


@pytest.mark.parametrize("temperature", [1e-40, 1e100])
def test_temperature_outside_normal_fp32_range_is_rejected(temperature):
    with pytest.raises(ValueError, match="temperature"):
        engine_module.validate_sampling_config(temperature, None)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_extreme_finite_logits_preserve_probability(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    logits = torch.tensor([[3e38, -3e38, -torch.inf]], device=device)
    monkeypatch.setattr(torch, "multinomial", lambda probs, **kwargs: probs)
    probs = engine_module.sample_next_token(logits, None, temperature=3e38)
    torch.testing.assert_close(probs, torch.softmax(logits.double() / 3e38, -1).float())


@pytest.mark.parametrize("temperature", [1e-12, 1e12])
@pytest.mark.parametrize("top_k", [0, 4])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_low_and_high_temperature_keeps_ties_and_masked_probabilities_valid(monkeypatch, temperature, top_k, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    logits = torch.tensor([[2.0, 2.0, 1.0, -torch.inf],
                           [3.0, -torch.inf, -torch.inf, -torch.inf]], device=device)
    captured = []
    original = torch.multinomial

    def sample(probs, *args, **kwargs):
        captured.append(probs.clone())
        return original(probs, *args, **kwargs)

    monkeypatch.setattr(engine_module.torch, "multinomial", sample)
    sampled = engine_module.sample_next_token(
        logits, torch.Generator(device=device).manual_seed(7), temperature, top_k,
    )
    probs, = captured
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2, dtype=probs.dtype, device=device))
    assert probs[0, 0] == probs[0, 1] > 0
    assert probs[0, 3] == 0
    assert torch.equal(probs[1], torch.tensor([1., 0., 0., 0.], dtype=probs.dtype, device=device))
    expected_first = ([0.5, 0.5, 0., 0.] if temperature < 1 else [1 / 3, 1 / 3, 1 / 3, 0.])
    torch.testing.assert_close(probs[0], torch.tensor(expected_first, dtype=probs.dtype, device=device))
    assert sampled[1].item() == 0


@pytest.mark.parametrize("temperature", [0.6, 1.])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ordinary_temperature_preserves_fp32_probabilities_and_seeded_sample(monkeypatch, temperature, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    logits = torch.tensor([[2.0, 1.0, 0.0, -torch.inf], [0.3, 0.2, 0.1, -torch.inf]], device=device)
    reference_probs = torch.softmax((logits - logits.max(dim=-1, keepdim=True).values) / temperature, dim=-1)
    original = torch.multinomial
    reference = original(reference_probs, 1, generator=torch.Generator(device=device).manual_seed(19))
    captured = []

    def sample(probs, *args, **kwargs):
        captured.append(probs.clone())
        return original(probs, *args, **kwargs)

    monkeypatch.setattr(engine_module.torch, "multinomial", sample)
    actual = engine_module.sample_next_token(logits, torch.Generator(device=device).manual_seed(19), temperature)
    assert captured[0].dtype == torch.float32
    torch.testing.assert_close(captured[0], reference_probs, rtol=0, atol=0)
    assert torch.equal(actual, reference)


def test_generate_batch_metadata_keeps_terminal_and_forced_tokens(monkeypatch):
    class ForcedFirstState(engine_module.RowState):
        def __init__(self, current_tokens=None):
            super().__init__(current_tokens)
            self.forced_tokens.append(65)

    monkeypatch.setattr(engine_module, "RowState", ForcedFirstState)
    results, masks, metadata = Engine(CountingModel(next_token=260), ByteTokenizer()).generate_batch(
        [261, 72], max_tokens=2, temperature=0.0, return_metadata=True,
    )
    assert results == [[261, 72, 65]]
    assert masks == [[0, 0, 0]]
    assert metadata == [dict(
        finish_reason="eos", generated_count=2, last_token_id=260,
        terminal_token_id=260, generated_token_ids=[65, 260],
        generated_sample_masks=[0, 1],
    )]


def test_phase_observer_sees_prefill_first_sample_and_cache_copy():
    phases = []

    def observe(name, run):
        phases.append(name)
        return run()

    steps = list(Engine(CountingModel(), ByteTokenizer()).generate_steps(
        [261, 72], num_samples=2, max_tokens=2, temperature=0.0,
        phase_observer=observe,
    ))
    assert len(steps) == 2
    assert phases == ["prefill", "first_sample", "cache_replication"]


@pytest.mark.parametrize("size,lengths", [(1, [1]*6), (2, [2, 2, 2]), (4, [4, 2]), (8, [6])])
def test_chunked_prefill_observed_once(size, lengths):
    model = CountingModel()
    observed = []

    def observe(forward):
        logits = forward()
        observed.append(model.forward_lengths.copy())
        return logits

    steps = list(Engine(model, ByteTokenizer()).generate_steps(
        [261, 1, 2, 3, 4, 5], num_samples=2, max_tokens=2, temperature=0,
        prefill_chunk_size=size, prefill_observer=observe,
    ))
    assert observed == [lengths]
    assert model.forward_lengths == lengths + [1]
    assert len(steps) == 2


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_prefill_chunk_size(size):
    model = CountingModel()
    with pytest.raises(ValueError, match="prefill_chunk_size"):
        list(Engine(model, ByteTokenizer()).generate_steps([261, 1], prefill_chunk_size=size))
    assert model.forward_lengths == []


@pytest.mark.parametrize("penalty", [0, -1, True, float("nan"), float("inf"), 1e-99, 1e80])
def test_repetition_invalid(penalty):
    model = CountingModel()
    with pytest.raises(ValueError, match="repetition_penalty"):
        list(Engine(model, ByteTokenizer()).generate_steps([1], repetition_penalty=penalty))
    assert not model.forward_lengths


def test_repetition_history_and_row_isolation(monkeypatch):
    class Scores(MockModel):
        def forward(self, *args, **kwargs):
            logits = super().forward(*args, **kwargs)
            logits[..., 7:11] = torch.tensor([6., -2., 5., 4.])
            return logits

    calls = []

    def sample(logits, rng, temperature, top_k):
        calls.append(logits[:, 7:11].tolist())
        return torch.tensor([[9], [10]])

    monkeypatch.setattr(engine_module, "_sample_next_token", sample)
    engine = Engine(Scores(), ByteTokenizer())
    list(engine.generate_steps([7, 8, 7], num_samples=2, max_tokens=2, prefill_chunk_size=1,
                               repetition_penalty=2, enable_tools=False))
    assert calls == [[[3, -4, 5, 4]] * 2, [[3, -4, 2.5, 4], [3, -4, 5, 2]]]
    for extra in (dict(speculative=True), dict(action_logp_observer=lambda *x: None)):
        with pytest.raises(ValueError, match="repetition_penalty"):
            list(engine.generate_steps([7], repetition_penalty=2, **extra))
