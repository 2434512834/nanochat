"""Inference benchmark accounting must distinguish useful output from work."""

from types import SimpleNamespace

import pytest

from eval import infer_bench
from eval.infer_regression import MATCH_FIELDS, compare_reports, distribution


@pytest.mark.parametrize("num_tokens", [1, *range(2, 10), 10, 2048])
def test_build_prompt_has_exact_requested_length(num_tokens):
    from test_engine import ByteTokenizer

    tokenizer = ByteTokenizer()
    tokens = infer_bench.build_prompt(tokenizer, num_tokens)
    assert len(tokens) == num_tokens
    assert tokens[0] == tokenizer.get_bos_token_id()


def test_build_prompt_grows_until_actual_encoding_is_long_enough():
    class CompressedTokenizer:
        def __init__(self):
            self.calls = 0

        def get_bos_token_id(self):
            return 999

        def encode(self, text, *, prepend):
            self.calls += 1
            # A tokenizer with very long merges invalidates any fixed estimate
            # of how many tokens each paragraph supplies.
            return [prepend, *range((len(text) + 511) // 512)]

    tokenizer = CompressedTokenizer()
    tokens = infer_bench.build_prompt(tokenizer, 19)
    assert len(tokens) == 19
    assert tokens[0] == 999
    assert tokenizer.calls > 1


@pytest.mark.parametrize("num_tokens", [0, -1, True, 1.5])
def test_build_prompt_rejects_invalid_length(num_tokens):
    with pytest.raises(ValueError, match="positive integer"):
        infer_bench.build_prompt(None, num_tokens)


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


def test_replication_in_wall_time_and_separate_diagnostic(fake_cuda, monkeypatch):
    now = 0

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(infer_bench.time, "perf_counter", lambda: now)

    class TimedEngine(ScriptedEngine):
        def generate_steps(self, tokens, **kwargs):
            self.calls.append(kwargs)
            advance(3)
            yield self.steps[0]
            if "phase_observer" in kwargs:
                kwargs["phase_observer"]("cache_replication", lambda: advance(7))
            else:
                advance(7)
            for step in self.steps[1:]:
                advance(2)
                yield step

    engine = TimedEngine([
        make_step([65]*2, [True]*2, [1]*2, [i < 3]*2, [None]*2, [i]*2)
        for i in range(1, 4)
    ])
    result = infer_bench.bench_generate(engine, [1], 2, 3, 0.0)
    assert result["ttft"] == 3
    assert "phase_observer" not in engine.calls[0]
    assert "prefill_observer" not in engine.calls[0]
    assert result["step_times"] == [9, 2]
    assert result["rows"][0]["tpot_sec"] == 5.5
    assert result["request_time"] == 14
    trace = infer_bench.bench_generate(engine, [1], 2, 3, 0.0, diagnostic=True)
    assert trace["phase_sec"]["cache_replication"] == 7
    assert trace["decode_step_excluding_replication_sec"] == [2, 2]
    assert "rows" not in trace


def test_tpot_uses_individual_completion_and_excludes_singletons(fake_cuda, monkeypatch):
    times = iter([0, 3, 3, 5, 5, 13, 13, 13])
    monkeypatch.setattr(infer_bench.time, "perf_counter", lambda: next(times))
    engine = ScriptedEngine([
        make_step([65, 65, 260], [True]*3, [1]*3, [True, True, False], [None, None, "eos"], [1]*3),
        make_step([66, 260, 0], [True, True, False], [0, 1, 0], [True, False, False],
                  [None, "eos", None], [2, 2, 1]),
        make_step([67, 0, 0], [True, False, False], [1, 0, 0], [False]*3,
                  ["length", None, None], [3, 2, 1]),
    ])
    result = infer_bench.bench_generate(engine, [1], 3, 3, 0)
    rows = result["rows"]
    assert [r["completion_sec"] for r in rows] == [13, 5, 3]
    assert [r["tpot_sec"] for r in rows] == [5, 2, None]
    assert rows[0]["forced_tokens"] == 1
    assert rows[1]["terminal_tokens"] == 1
    assert rows[2]["visible_output_tokens"] == 0
    summary = infer_bench.latency_summary([result])
    assert summary["decode_step_p50_sec"] == 5
    assert summary["request_tpot_p50_sec"] == 3.5
    assert summary["request_tpot_p95_sec"] == pytest.approx(4.85)
    assert summary["completion_p50_sec"] == 5
    assert summary["frame_itl_p95_sec"] == pytest.approx(7.7)
    combined = infer_bench.latency_summary([result, {"step_times": [9], "emission_intervals_sec": [10],
                                                    "rows": [{"tpot_sec": 9, "completion_sec": 12}]}])
    assert combined["request_tpot_count"] == 3
    assert combined["request_tpot_p50_sec"] == 5
    assert combined["decode_step_p50_sec"] == 8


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
    summary = infer_bench.latency_summary([result])
    assert summary["request_tpot_count"] == 0
    assert summary["request_tpot_p50_sec"] is None
    assert summary["decode_step_p95_sec"] is None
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


def test_regression_checks_environment_and_trial_evidence():
    thresholds = dict(regression_percent=5., memory_percent=5., min_throughput=0.,
                      min_improvement_percent=0.)
    before = dict.fromkeys(MATCH_FIELDS, "same")
    before.update(sweep=[], prefill={"gpu_forward_samples_sec": [1.] * 5})
    after = dict(before, prefill={"gpu_forward_samples_sec": [1.2] * 5})
    assert compare_reports(before, after, **thresholds)["status"] == "FAIL"
    after["prefill"]["gpu_forward_samples_sec"] = [1.2] * 4 + [1.01]
    assert compare_reports(before, after, **thresholds)["status"] == "WARNING"
    after["prefill"]["gpu_forward_samples_sec"] = [1.2] * 4 + [.9]
    assert compare_reports(before, after, **thresholds)["status"] == "WARNING"
    assert compare_reports(before, dict(after, gpu="other"), **thresholds)["status"] == "INCONCLUSIVE"
    assert not distribution([1.] * 19)["tail_sample_adequate"]["p95"]
