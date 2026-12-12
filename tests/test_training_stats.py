from nanochat.training_stats import TrainingStepWindow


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
