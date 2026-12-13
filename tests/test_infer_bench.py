"""Inference benchmark accounting must distinguish useful output from work."""

from types import SimpleNamespace

import pytest

from scripts import infer_bench


def make_step(tokens, active, masks, next_active, reasons, counts):
    return SimpleNamespace(
        token_ids=tokens,
        active_mask=active,
        token_masks=masks,
        next_active=next_active,
        finish_reason=reasons,
        generated_count=counts,
    )


class ScriptedEngine:
    def __init__(self, steps):
        self.steps = steps
        self.calls = []
        self.model = SimpleNamespace(get_device=lambda: "cuda:0")

    def generate_steps(self, tokens, **kwargs):
        self.calls.append(kwargs)
        yield from self.steps


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(infer_bench.torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(infer_bench.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(infer_bench.torch.cuda, "max_memory_allocated", lambda device: 1234)
    monkeypatch.setattr(infer_bench.torch.cuda, "max_memory_reserved", lambda device: 5678)


def test_mixed_completion_counts_only_active_rows(fake_cuda):
    engine = ScriptedEngine([
        make_step([260, 65], [True, True], [1, 1], [False, True], ["eos", None], [1, 1]),
        make_step([260, 66], [False, True], [0, 1], [False, True], [None, None], [1, 2]),
        make_step([260, 67], [False, True], [0, 1], [False, False], [None, "length"], [1, 3]),
    ])

    result = infer_bench.bench_generate(engine, [1, 2], 2, 3, 0.0)

    assert result["frames"] == 3
    assert result["valid_output_tokens"] == 4
    assert result["visible_output_tokens"] == 3
    assert result["terminal_tokens"] == 1
    assert result["decode_valid_tokens"] == 2
    assert result["finish_reasons"] == ["eos", "length"]
    assert result["peak_vram_allocated"] == 1234
    assert result["peak_vram_reserved"] == 5678
    assert result["request_time"] >= result["ttft"] > 0
    assert len(result["step_times"]) == 2
    assert engine.calls[0]["stop_on_terminal"] is True
    assert engine.calls[0]["enable_tools"] is True


def test_fixed_mode_is_explicitly_synthetic(fake_cuda):
    engine = ScriptedEngine([
        make_step([260], [True], [1], [True], [None], [1]),
        make_step([65], [True], [1], [False], ["length"], [2]),
    ])

    result = infer_bench.bench_generate(engine, [1, 2], 1, 2, 0.0, mode="fixed")

    assert result["mode"] == "fixed"
    assert result["frames"] == 2
    assert result["valid_output_tokens"] == 2
    assert engine.calls[0]["stop_on_terminal"] is False
    assert engine.calls[0]["enable_tools"] is False


def test_all_rows_end_on_first_frame_has_no_decode_metric(fake_cuda):
    engine = ScriptedEngine([
        make_step([260, 260], [True, True], [1, 1], [False, False],
                  ["eos", "eos"], [1, 1]),
    ])

    result = infer_bench.bench_generate(engine, [1, 2], 2, 64, 0.0)

    assert result["frames"] == 1
    assert result["step_times"] == []
    assert result["valid_output_tokens"] == 2
    assert result["visible_output_tokens"] == 0
    assert result["finish_reasons"] == ["eos", "eos"]


def test_prefill_events_bracket_exactly_one_engine_forward(monkeypatch):
    calls = []

    class FakeEvent:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            calls.append("record")

        def elapsed_time(self, other):
            return 2.5

    class ObservedEngine(ScriptedEngine):
        def generate_steps(self, tokens, **kwargs):
            def actual_forward():
                calls.append("forward")
                return "logits"

            assert kwargs["prefill_observer"](actual_forward) == "logits"
            yield make_step([65], [True], [1], [False], ["length"], [1])

    monkeypatch.setattr(infer_bench.torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(infer_bench.torch.cuda, "synchronize", lambda device: None)
    engine = ObservedEngine([])

    assert infer_bench.bench_prefill_forward(engine, [1, 2]) == pytest.approx(0.0025)
    assert calls == ["record", "forward", "record"]
