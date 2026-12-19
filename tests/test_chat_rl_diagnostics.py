from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from scripts.chat_rl_config import validate_runtime_config
from scripts.chat_rl_diagnostics import (
    ActionTrace, PolicyAudit, WindowStats, reduce_action_stats, score_group, validate_rank_settings,
)
from scripts.chat_rl_rollout import tensorize_rollouts
from scripts.chat_rl_state import update_decision
from scripts.chat_sft_core import capture_training_rng
from scripts.rl_audit import calibrate, read_rows, review
from test_engine import ByteTokenizer


def test_audit_rejects_impossible_counts_even_on_resumed_runs():
    update = dict(event="update", step=7, successful_update_step=3, valid_targets=4,
                  sampled_tokens=4, zero_reward_groups=0, full_reward_groups=0,
                  mixed_reward_groups=1, reward_groups=1, mixed_group_sampled_tokens=4)
    final = dict(event="finished", step=7, successful_update_step=3, status="complete")
    evaluation = dict(event="evaluation", step=7, pass_k={"pass@1": 0.5})
    assert review([update, evaluation, final])["passed"]
    for changes in (dict(mixed_reward_groups=0, zero_reward_groups=1),
                    dict(mixed_group_sampled_tokens=5), dict(sampled_tokens=-1)):
        assert not review([{**update, **changes}, evaluation, final])["passed"]
    for changes in (dict(step=9), dict(successful_update_step=9)):
        assert not review([update, evaluation, {**final, **changes}])["passed"]


def test_diagnostics_keep_failure_category_and_reject_inline_conflict():
    from scripts.chat_rl_diagnostics import answer_status, classify_failure
    error = RuntimeError("reward parser")
    error.__cause__ = FloatingPointError("reward")
    assert classify_failure(error) == "nonfinite"
    assert answer_status("Earlier #### 11\n#### 10", 0) == "multiple"


def test_calibration_and_fault_separation():
    cases = read_rows(Path(__file__).resolve().parents[1] / "eval/rl_reward_checks.jsonl")
    assert calibrate(cases)["passed"]
    assert calibrate([{**cases[0], "expected": 0}])["counts"]["false_positive"] == 1
    with pytest.raises(FloatingPointError):
        score_group(SimpleNamespace(reward=lambda *a: float("nan")), {}, ByteTokenizer(), [[1]], 0, [{}])
    with pytest.raises(ValueError, match="GradScaler"):
        validate_runtime_config(SimpleNamespace(compute_dtype="float16"), 1)
    assert not review([], max_kl=1)["passed"]


@pytest.mark.parametrize("device,dtype,tol", [
    ("cpu", "float32", 1e-5),
    pytest.param("cuda", "bfloat16", .03, marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires BF16")),
])
def test_cached_sampling_and_training_logp(device, dtype, tol):
    torch.manual_seed(31)
    model = GPT(GPTConfig(sequence_len=32, vocab_size=262, n_layer=2, n_head=4,
                          n_kv_head=2, n_embd=128, window_pattern="L", compute_dtype=dtype)).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    model.eval()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 65, 66]
    options = dict(num_samples=2, max_tokens=7, seed=111, temperature=1., top_k=0,
                   enable_tools=False, return_metadata=True)
    reference = engine.generate_batch(prompt, **options)
    trace = ActionTrace(2)
    sampled = engine.generate_batch(prompt, **options, action_logp_observer=trace)
    assert sampled == reference
    metadata = sampled[2]
    trace.attach(metadata)
    _, inputs, targets = tensorize_rollouts(prompt, metadata, 260, device)
    model.train()
    logp = -model(inputs, targets, loss_reduction="none").view_as(inputs)
    audit = PolicyAudit()
    audit.record(inputs, targets, logp, metadata)
    light = PolicyAudit(replay=False)
    light.record(inputs, targets, logp, metadata)
    no_replay = reduce_action_stats(light.measure(None, device), False)
    assert "sampled_logp_update_mae" not in no_replay
    (-logp.sum()).backward()
    grads = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    rng = capture_training_rng(device)
    stats = reduce_action_stats(audit.measure(model, device), False)
    assert no_replay == {key: stats[key] for key in no_replay}
    assert model.training and capture_training_rng(device) == rng
    assert stats["rollout_train_logp_max_abs"] < tol
    assert stats["probe_sampled_actions"] == int((targets >= 0).sum())
    assert stats["sampled_logp_update_mae"] < tol
    torch.optim.SGD(model.parameters(), lr=.001).step()
    assert reduce_action_stats(audit.measure(model, device), False)["sampled_logp_update_mae"] > 0
    for p, grad in zip(model.parameters(), grads):
        assert p.grad is None if grad is None else torch.equal(p.grad, grad)
    with pytest.raises(ValueError, match="full-policy"):
        engine.generate_batch(prompt, **dict(options, top_k=3), action_logp_observer=trace)


def test_action_trace_skips_tool_and_ended_rows():
    observer = ActionTrace(2)
    observer((0, 1), torch.tensor([-1., -2.]))
    observer((1,), torch.tensor([-3.]))
    items = [{"generated_sample_masks": [1]}, {"generated_sample_masks": [1, 0, 1]}]
    observer.attach(items)
    assert items[1]["sampled_logps"] == [-2., -3.]
    with pytest.raises(ValueError, match="count mismatch"):
        observer.attach([items[0], items[0]])


@pytest.mark.parametrize("reason,mask", [("length", 1), ("eos", 0)])
def test_reject_invented_or_forced_terminal(reason, mask):
    item = dict(finish_reason=reason, generated_count=1, last_token_id=260, terminal_token_id=260,
                generated_token_ids=[260], generated_sample_masks=[mask])
    with pytest.raises(ValueError, match="terminal"):
        tensorize_rollouts([261], [item], 260, "cpu")


def _rank(rank, path):
    dist.init_process_group("gloo", init_method="file://" + path, world_size=2, rank=rank,
                            timeout=timedelta(seconds=45))
    try:
        class Args:
            audit_logp = bool(rank)

            def __getattr__(self, name):
                return 1
        with pytest.raises(ValueError, match="audit_logp"):
            validate_rank_settings(Args())
        window = WindowStats()
        window.add([dict(generated_count=1, raw_reward=rank, generated_sample_masks=[rank],
                         finish_reason="length" if rank else "eos", answer_markers=1,
                         answer_status="correct" if rank else "wrong")], 1)
        stats = window.reduce("cpu", True)
        assert stats["trajectory_rows"] == 2 and stats["trajectory_zero_action_rows"] == 1
        assert stats["truncated_accuracy"] == 1 and stats["completed_accuracy"] == 0
        assert stats["reward_population_variance"] == .25
        values = torch.tensor([2, 1., 0., 2., 2., .8, 1.5], dtype=torch.float64) * rank
        metrics = reduce_action_stats(values, True)
        assert metrics["probe_sampled_actions"] == 2 and metrics["sampled_logp_update_mae"] == 1
        assert metrics["rollout_train_logp_max_abs"] == .8
        for counts, expected in [([rank, rank], None), ([rank, 0], "no_mixed_reward_group"),
                                 ([0, 0], "zero_valid_targets")]:
            counts = torch.tensor(counts)
            dist.all_reduce(counts)
            assert update_decision(*counts.tolist()) == expected
    finally:
        dist.destroy_process_group()


def test_two_rank_empty_and_active(tmp_path):
    torch.multiprocessing.spawn(_rank, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)
