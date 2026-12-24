from nanochat.training_stats import TrainingStepWindow


def test_global_token_rates_drop_warmup_and_remote_compile_and_include_short_tail():
    window = TrainingStepWindow(1)
    assert not window.record_step(60, input_tokens=100, supervised_tokens=90)
    assert not window.record_step(25, compiled=True, input_tokens=100, supervised_tokens=90)
    assert window.record_step(2, input_tokens=100, supervised_tokens=60)
    window.record_step(1, input_tokens=100, supervised_tokens=70)
    assert window.summarize(lambda times: [times[0], 3, float("inf")]) == (1, 3)
    window.record_step(1, input_tokens=20, supervised_tokens=8)
    assert window.summarize(list) == (1, 1)
    stats = window.metrics()
    assert stats["train/run_steady_step_ms"] == 2000
    assert stats["train/run_steady_tok_per_sec"] == 30
    assert stats["train/run_steady_supervised_tok_per_sec"] == 17


def test_short_sft_context_caps_long_and_sliding_attention_without_mutation():
    from types import SimpleNamespace
    from nanochat.model_config import GPTConfig
    from nanochat.model_stats import ModelStats
    config = GPTConfig(n_head=2, n_kv_head=2, n_layer=2, n_embd=64, sequence_len=512)
    model = SimpleNamespace(config=config,
                            window_sizes=[(-1, 0), (31, 0)], num_matmul_params=lambda: 10)
    assert ModelStats.estimate_flops(model, sequence_len=128) == 60 + 12 * 64 * (128 + 32)
    assert ModelStats.estimate_flops(model) == 60 + 12 * 64 * (512 + 32)


def unexpected_rank_reduction(_):
    raise AssertionError("An empty timing window should skip rank reduction")


def test_reports_keep_warmup_progress_and_consume_stable_samples():
    window = TrainingStepWindow(warmup_steps=11)
    for _ in range(10):
        window.record_step(100.0)
    assert window.summarize(unexpected_rank_reduction) == (0, 0.0)

    window.record_step(100.0)
    assert window.summarize(unexpected_rank_reduction) == (0, 0.0)

    window.record_step(1.5)
    window.record_step(2.0)
    assert window.summarize(list) == (2, 3.5)
    assert window.summarize(unexpected_rank_reduction) == (0, 0.0)

    window.record_step(3.0)
    assert window.summarize(list) == (1, 3.0)


def test_resumed_process_starts_a_new_warmup():
    original = TrainingStepWindow(warmup_steps=11)
    for _ in range(12):
        original.record_step(1.0)
    assert original.summarize(list) == (1, 1.0)

    resumed = TrainingStepWindow(warmup_steps=11)
    for _ in range(11):
        resumed.record_step(100.0)
    assert resumed.summarize(unexpected_rank_reduction) == (0, 0.0)

    resumed.record_step(2.0)
    assert resumed.summarize(list) == (1, 2.0)


def test_summary_excludes_compilation_on_any_rank_and_sums_step_maxima():
    window = TrainingStepWindow(warmup_steps=0)
    window.record_step(2.0)
    window.record_step(7.0, compiled=True)
    window.record_step(3.0)
    window.record_step(11.0)
    window.record_step(6.0)

    def max_across_ranks(local_seconds):
        assert local_seconds == [2.0, float("inf"), 3.0, 11.0, 6.0]
        remote_seconds = [9.0, 8.0, float("inf"), 4.0, 1.0]
        return [max(local, remote) for local, remote in zip(local_seconds, remote_seconds)]

    assert window.summarize(max_across_ranks) == (3, 26.0)
