"""Focused regressions for the training audit's admission and evidence boundaries."""

import json
from types import SimpleNamespace

import pytest
import torch


def test_portable_stage_precision_ignores_ordinal_but_checks_sm():
    from nanochat.common import portable_precision

    def policy(device, sm):
        return dict(device=device, compute_dtype="bfloat16", strict_fp32=False, tf32_enabled=True,
                    reason=f"CUDA {device} SM {sm}; compute=bfloat16; TF32=enabled")

    left = portable_precision(policy("cuda:0", "8.0"))
    assert portable_precision(policy("cuda:1", "8.0")) == left
    assert portable_precision(policy("cuda:1", "8.9")) != left


def test_parallel_preflight_accepts_automatic_resume_but_blocks_new_run(tmp_path):
    from nanochat.distributed.topology import ParallelConfig

    existing = tmp_path / "base_checkpoints" / "prior"
    existing.mkdir(parents=True)
    (existing / "meta_000002.json").touch()
    config = ParallelConfig(data_parallel=2)
    env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0"}
    args = SimpleNamespace(model_tag="prior", resume_from_step=-1, resume=False, compile_graph_model=False,
                           continual_config=None)
    with pytest.raises(ValueError, match="explicitly resume"):
        config.prepare(args, lambda _: False, tmp_path, env)
    args.resume = True
    config.prepare(args, lambda _: False, tmp_path, env)
    assert args.resume_from_step == -1


def test_pending_retention_resume_is_ineligible_as_pipeline_input():
    from scripts.stage_pipeline import require_retention_evaluation

    for training in ({"retention_pending": True},
                     {"settings": {"retention_every": 10}, "after": None}):
        with pytest.raises(ValueError, match="terminal retention"):
            require_retention_evaluation({"stage_training": training}, "Fixture boundary")
    require_retention_evaluation({"stage_training": {"retention_pending": False,
                                                    "after": {"validation": {"loss": 1.0}}}}, "Fixture boundary")


def _eval_worker(rank, path):
    from datetime import timedelta
    import torch.distributed as dist
    from eval.loss_eval import evaluate_bpb

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        class Model:
            calls = 0
            placeholder_calls = 0
            expert = False

            def get_device(self):
                return torch.device("cpu")

            def __call__(self, x, y, **options):
                self.calls += 1
                if self.expert:
                    value = torch.zeros(1)
                    dist.all_reduce(value)
                    if y.eq(-1).all():
                        assert x.shape == y.shape == (1, 1) and x.eq(0).all()
                        self.placeholder_calls += 1
                return y.float()

        model = Model()
        byte_counts = torch.ones(4, dtype=torch.int)
        x = torch.ones((1, 4), dtype=torch.long)
        y = x + rank
        uneven = [(x, y)] * (1 + 2 * rank)
        expected_bpb = pytest.approx(1.75 / torch.log(torch.tensor(2.)).item())
        assert evaluate_bpb(model, uneven, 4, byte_counts) == expected_bpb
        model.expert = True
        model.calls = 0
        state = {"batch_metrics": {"documents_started": 1}}
        uneven_with_stats = [(x, y, state, None) for _ in uneven]
        metrics = evaluate_bpb(model, uneven_with_stats, 4, byte_counts,
                               return_details=True, expert_parallel=True)
        assert metrics == {"bpb": expected_bpb, "scored_bytes": 16,
                           "unique_documents": 4, "max_batches": 3}
        assert model.calls == 3
        assert model.placeholder_calls == (2 if rank == 0 else 0)

        with pytest.raises(ValueError, match="same evaluation forwards"):
            evaluate_bpb(model, [(x, y)], 4, byte_counts, expert_parallel=(rank == 0))
        assert model.calls == 3
        bad = (x, y[:, :1]) if rank == 0 else (x, y)
        with pytest.raises(ValueError, match="rank 0.*aligned"):
            evaluate_bpb(model, [bad], 4, byte_counts, expert_parallel=True)
        assert model.calls == 3
    finally:
        dist.destroy_process_group()


def test_base_expert_validation_entered_forward_on_matching_ranks(tmp_path):
    torch.multiprocessing.spawn(_eval_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)


def test_sft_report_requires_data_counts_qualification_and_configured_suites():
    from scripts.chat_sft_core import validate_sft_final_eval_report
    from test_campaign import sft_quality_fixture

    metrics = {"bpb": 1.3, "valid_targets": 2, "valid_bytes": 3}
    metadata, report = sft_quality_fixture(4, "checkpoint", "synthetic")
    metadata["sft_eval_protocol"].update(test_steps=1, chatcore_required=True)
    report.update(test=metrics, chatcore={"overall": .4, "categorical": .4, "tasks": {"fixture": .4}})
    val = report["validation"]
    validate_sft_final_eval_report(report, 4, "checkpoint", metadata=metadata, require_qualified=True)
    for key, bad in (("validation", None), ("validation", dict(val, valid_bytes=0)),
                     ("validation", dict(val, valid_targets=1)),
                     ("validation", dict(val, qualification={"accepted": False})), ("test", None),
                     ("chatcore", {"anything": True}), ("evaluation_data_fingerprint", "other")):
        with pytest.raises(ValueError):
            validate_sft_final_eval_report(dict(report, **{key: bad}), 4, "checkpoint",
                                           metadata=metadata, require_qualified=True)
    metadata["sft_eval_protocol"]["version"] = 2
    with pytest.raises(ValueError, match="Unsupported SFT final evaluation protocol"):
        validate_sft_final_eval_report(report, 4, "checkpoint", metadata=metadata)


@pytest.mark.parametrize("kind,content,answer,verifiable", [
    ("MMLU", "A", "A", False),
    ("GSM8K", [{"type": "text", "text": "abc #### 42"}], "42", False),
    ("Local", "复制 😀", "复制 😀", True),
    ("Local", "plain dialogue", "", False),
])
def test_indexed_answer_region_marks_only_aligned_assistant_content(kind, content, answer, verifiable):
    from nanochat.reasoning.protocol import REGION_IDS
    from scripts.chat_sft_core import mark_verifiable_answer
    from tokenizer_test_helpers import make_tokenizer

    tokenizer = make_tokenizer(merges=False)
    end = tokenizer.encode_special("<|assistant_end|>")
    row = {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": content}]}
    ids, masks = tokenizer.render_conversation(row)
    rendered = ids, masks, [REGION_IDS["general"] if keep else 0 for keep in masks], 0
    marked = mark_verifiable_answer(rendered, row, kind, tokenizer, end, verifiable=verifiable)
    assert marked[:2] == rendered[:2]
    assert marked[2][-1] != REGION_IDS["answer"]
    assert tokenizer.decode([token for token, region in zip(ids, marked[2])
                             if region == REGION_IDS["answer"]]) == answer
    assert mark_verifiable_answer((*rendered[:3], 1), row, kind, tokenizer, end,
                                  verifiable=verifiable)[2] == rendered[2]


def test_training_split_and_replay_holdout(tmp_path):
    from nanochat.training_routes.admission import validate_declared_split
    from nanochat.training_routes.holdout import local_proof

    validate_declared_split({"split": "dev"}, True)
    for label in ("test", "validation", "ood"):
        with pytest.raises(ValueError, match="Forbidden.*training"):
            validate_declared_split({"split": label}, False)
    conversation = lambda prompt: {"messages": [{"role": "user", "content": prompt},
                                                 {"role": "assistant", "content": "a"}]}
    plan, train, val = (tmp_path / name for name in ("config.json", "train.jsonl", "val.jsonl"))
    plan.write_text(json.dumps({"domains": {"domain": {"train": train.name, "validation": val.name}}}))
    train.write_text(json.dumps({"prompt": "dev", "response": "a"}))
    val.write_text(json.dumps({"prompt": "isolated", "response": "a", "split": "validation"}))
    data = {"train": [conversation("train")], "val": [conversation("val")]}
    with pytest.raises(ValueError, match="leakage"):
        local_proof(data, [conversation("dev")], 1, "source", "data", continual_path=plan)
    train.write_text(json.dumps({"prompt": "new replay example", "response": "a"}))
    proof = local_proof(data, [conversation("dev")], 1, "source", "data", continual_path=plan)
    assert set(proof["local_overlap_check"]["continual_files_sha256"]["domain"]) == {"train", "validation"}


def test_bf16_rejects_repeated_arms_wrong_config_and_incomplete_boundaries(tmp_path):
    from experiments.bf16_feasibility.evidence import digest, validate_result, verified_replays

    cfg = dict(steps=2, extension_steps=4, val_every=2, overfit_max_train_loss=1.25,
               overfit_min_gap=.35)
    history = [dict(step=0, train_loss=4., validation_loss=4.),
               dict(step=2, train_loss=1., validation_loss=2.)]
    identity = dict(arm="A", config=cfg, data="data")
    row = dict(arm="A", status="complete", steps=2, identity=identity, model_config=cfg,
               history=history, overfit_at_3000=True, final_validation_loss=2., best_validation_loss=2.,
               best_step=2, nan_events=0, inf_events=0, parameter_anomaly_events=0)
    validate_result(row, cfg, "data", "A")
    for altered in (dict(row, steps=1), dict(row, model_config=dict(cfg, steps=3)),
                    dict(row, history=history + history[-1:])):
        with pytest.raises(ValueError):
            validate_result(altered, cfg, "data", "A")
    checkpoint = tmp_path / "A" / "latest.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"fixture")
    replay = dict(arm="A", passed=True, saved_step=2, replayed_step=3, replay_count=2,
                  identity=identity, checkpoint_sha256=digest(checkpoint), loss_difference=0,
                  tensor_key_sets_equal=True, different_tensors=[], tensors_compared=2)
    assert set(verified_replays([replay], {"A": row}, tmp_path)) == {"A"}
    assert not verified_replays([replay, replay], {"A": row}, tmp_path)
    assert not verified_replays([dict(replay, replayed_step=4)], {"A": row}, tmp_path)


def test_attempt_boundaries_and_flash_protocol(tmp_path):
    from experiments.summarize_flash_pair import formal_rounds
    from scripts.optimization_profile import summarize_training_events

    log = tmp_path / "segment.jsonl"
    row = dict(attempt_id="a", event="update", step=1, nominal_tokens=100, valid_targets=90, step_seconds=1)
    finished = dict(attempt_id="a", event="finished", step=1, attempt_updates=1,
                    nominal_tokens=100, valid_targets=90, attempt_wall_seconds=2)

    def write(*rows):
        log.write_text("".join(json.dumps(item) + "\n" for item in rows))

    write(row, finished)
    result = summarize_training_events([log], warmup_per_attempt=11)
    assert result["steady_valid_tokens_per_second"] is None
    assert result["end_to_end_valid_tokens_per_second"] == 45.
    with pytest.raises(ValueError, match="duplicate attempt"):
        summarize_training_events([log, log])
    write(row, row, finished)
    with pytest.raises(ValueError, match="consecutive and unique"):
        summarize_training_events([log])
    for rounds in (12, 66):
        with pytest.raises(ValueError, match="balanced"):
            formal_rounds(rounds, 3)
    formal_rounds(68, 3)


@pytest.mark.parametrize("gpu", ["NVIDIA A800", "NVIDIA GeForce RTX 4060 Ti", None])
def test_performance_report_uses_captured_environment(tmp_path, monkeypatch, gpu):
    import sys
    from experiments.performance.report import render

    source, dest = tmp_path / "measurements", tmp_path / "reports"
    source.mkdir()
    parity = dict(loss_abs=0., gradient_max_abs=0., gradient_rel_l2=0., parameter_after_first_max_abs=0.)
    rows = [dict(label=label, tokens_s=100., wall_step_ms=2., peak_allocated_mib=10.,
                 samples_gpu_ms=[2.] * 20, vs_default=parity,
                 loss_finite=True, gradients_finite=True, parameters_finite=True)
            for label in ("default", "optimized", "optimized", "default") * 3]
    raw = dict(config={"rounds": 3, "warmup": 5, "steps": 20}, rows=rows)
    if gpu is not None:
        raw["measurement_environment"] = {"gpu": gpu, "visible_gpu_driver_query": "fixture",
                                          "remote_tracking_main": None}
    path = source / "gdn_qsa_abba.json"
    path.write_text(json.dumps(raw))
    original = path.read_bytes()
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    render(source, dest, source)
    assert json.loads((dest / "results.json").read_text())["environment"]["gpu"] == gpu
    assert "remote_tracking_main `未记录`" in (dest / "repository_audit.md").read_text(encoding="utf-8")
    assert original == path.read_bytes()


def test_reward_head_question_variants_remain_distinct_from_arithmetic_changes(tmp_path):
    from nanochat.training_routes.admission import REWARD_QUESTION_NORMALIZATION, prompt_key, reward_question_key
    from nanochat.training_routes.pipeline_audit import audit_stage_splits, imported_reward

    form = "请问，1+1？"
    assert prompt_key(form) != prompt_key("1+1")
    assert reward_question_key(form) == reward_question_key("1+1")
    assert all(reward_question_key(form) != reward_question_key(other)
               for other in ("1+2", "-1+1", "不是1+1", "Alice 的 1+1"))
    path = tmp_path / "reward.pt"
    torch.save({"prompts": [prompt_key(form).hex()],
                "reward_question_normalization": REWARD_QUESTION_NORMALIZATION,
                "reward_prompts": [reward_question_key(form).hex()]}, path)
    _, keys = imported_reward({"args": ["--online-reward", str(path)]})
    with pytest.raises(ValueError, match="Imported reward head overlaps"):
        audit_stage_splits([], [dict(messages="1+1")], reward_prompts=keys)
    audit_stage_splits([], [dict(messages="1+2")], reward_prompts=keys)


def test_rlvr_temperature_and_audited_group_normalization(monkeypatch):
    from copy import deepcopy
    import random
    from nanochat.training_routes import policy
    from nanochat.training_routes.agent_examples import task_key
    from nanochat.training_routes.advantages import group_advantages
    from scripts.rlvr_train import backward_group

    class FixedLogits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.tensor([[0., 1.], [1., -.5], [.5, 1.]]))

        def forward(self, ids):
            return self.table[ids]

    device = torch.device("cpu")
    one, two, flat = ([0], [1]), ([1], [1]), ([2], [0])
    torch.testing.assert_close(policy.token_logps(FixedLogits(), one, device, temperature=.5),
                               torch.tensor([0., 2.]).log_softmax(0)[1:])
    native, audited = FixedLogits(), FixedLogits()
    args = SimpleNamespace(**(policy.DEFAULTS | dict(group_size=2, advantage="center", prefetch_groups=0,
                                                    temperature=.5)))
    advantages = group_advantages(torch.tensor([1., 0.]), "center").tolist()
    backward_group(native, list(zip((one, two), advantages)), device, .5, temperature=.5)

    def sample(_model, _tok, example, *_):
        return [(one, 1.), (two, 0.)] if example == (one,) else [(flat, 0.), (flat, 0.)]

    monkeypatch.setattr(policy, "sample_group", sample)
    group = SimpleNamespace(size=1, totals=lambda values: tuple(values))
    op = torch.optim.AdamW(audited.parameters())
    _, result = policy.policy_update(audited, None, [(one,), (flat,)], random.Random(42), 8, args, None,
                                     {task_key((one,)): ("exact",), task_key((flat,)): ("exact",)},
                                     group, device, None, 0., op, plain_sequence_objective=True)
    assert result["objective_normalization"] == {"mode": "sequence", "denominator": 4}
    torch.testing.assert_close(audited.table.grad, native.table.grad, rtol=0, atol=0)
    reference_op = torch.optim.AdamW(native.parameters())
    reference_op.step()
    op.step()
    torch.testing.assert_close(audited.table, native.table, rtol=0, atol=0)
    torch.testing.assert_close(op.state_dict(), deepcopy(reference_op.state_dict()), rtol=0, atol=0)

    args.dynamic_retries = 1
    calls = []

    def sample_with_retry(*_):
        calls.append(1)
        return [(one, float(len(calls) > 1)), (two, 0.)]

    monkeypatch.setattr(policy, "sample_group", sample_with_retry)
    _, result = policy.policy_update(audited, None, [(one,)], random.Random(42), 8, args, None,
                                     {task_key((one,)): ("exact",)}, group, device, None, 0., op)
    assert (result["sampled_trajectories"], result["active_trajectories"],
            result["retry_groups"], result["policy_epochs"]) == (4, 2, 1, 1)


def test_advanced_rlvr_rejects_auxiliary_only_group(monkeypatch):
    import random
    from nanochat.training_routes import policy
    from nanochat.training_routes.agent_examples import task_key

    sequence = ([0], [1])
    model = torch.nn.Linear(2, 2)
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters())
    args = SimpleNamespace(**(policy.DEFAULTS | dict(
        group_size=2, advantage="grpo", prefetch_groups=0, temperature=1.0)))
    monkeypatch.setattr(policy, "sample_group", lambda *a, **kw: [
        (sequence, .1, 0.), (sequence, .2, 0.),
    ])
    group = SimpleNamespace(size=1, totals=lambda values: tuple(values))
    with pytest.raises(ValueError, match="No reward variation"):
        policy.policy_update(model, None, [(sequence,)], random.Random(42), 8, args,
                             lambda *a: .5, {task_key((sequence,)): ("exact",)},
                             group, torch.device("cpu"), None, 0., optimizer)
    assert all(torch.equal(parameter, before) and parameter.grad is None
               for parameter, before in zip(model.parameters(), initial))
    assert not optimizer.state


@pytest.mark.parametrize("buffer,accumulation,committed", [(1, 1, 1), (8, 1, 1), (1, 2, 0), (8, 2, 0)])
def test_base_epoch_cap_uses_packed_documents(tmp_path, monkeypatch, buffer, accumulation, committed):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import test_base_signal_resume as base
    from test_base_four_step_resume import _prepare

    root, _, args = _prepare(tmp_path, monkeypatch, """
import nanochat.run_identity as identity
identity._git_revision = lambda _: None
""")
    dataset = tmp_path / "dataset"
    pq.write_table(pa.table({"text": ["abc"]}), dataset / "train" / "sample.parquet")
    policy = tmp_path / "controls.json"
    policy.write_text(json.dumps({"training_budget": {"max_epoch": 1}}))
    monkeypatch.setenv("NANOCHAT_TRAINING_OPS", str(policy))
    replace = {"--max-seq-len=8": "--max-seq-len=4",
               "--total-batch-size=16": f"--total-batch-size={4 * accumulation}",
               "--packing-buffer-size=4": f"--packing-buffer-size={buffer}",
               "--eval-every=2": "--eval-every=-1",
               "--data-shuffle-seed=321": "--shuffle-buffer-size=0"}
    result = base._run_training([replace.get(arg, arg) for arg in args], base_dir=root,
                                send_signal=False, profile=False)
    assert result.returncode == 130, result.stdout[-6000:] + result.stderr[-4000:]
    events = [row for log in root.rglob("events.jsonl") for row in base._events(log.parent)]
    assert sum(row["event"] == "update" for row in events) == committed
    finished, = [row for row in events if row["event"] == "finished"]
    assert finished["status"] == "budget_stopped" and finished["step"] == committed


def test_finite_base_tail_prefetch_and_terminal_recovery(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import test_base_signal_resume as base
    from test_base_four_step_resume import _prepare

    root, _, args = _prepare(tmp_path, monkeypatch, """
import nanochat.run_identity as identity
identity._git_revision = lambda _: None
""")
    pq.write_table(pa.table({"text": ["abc"]}), tmp_path / "dataset" / "train" / "sample.parquet")
    policy = tmp_path / "controls.json"
    policy.write_text(json.dumps({"training_budget": {"max_epoch": 1}}))
    monkeypatch.setenv("NANOCHAT_TRAINING_OPS", str(policy))
    replace = {"--max-seq-len=8": "--max-seq-len=4", "--total-batch-size=16": "--total-batch-size=8"}
    args = [replace.get(arg, arg) for arg in args] + ["--finalize-at-epoch-cap", "--prefetch", "--eval-final-only"]
    result = base._run_training(args, base_dir=root, send_signal=True, profile=False)
    assert result.returncode == 130, result.stdout[-6000:] + result.stderr[-4000:]
    events = [row for log in root.rglob("events.jsonl") for row in base._events(log.parent)]
    update, = [row for row in events if row["event"] == "update"]
    assert (update["valid_targets"], update["nominal_tokens"], update["lr_multiplier"]) == (3, 4, 1.0)
    checkpoint = root / "base_checkpoints" / "trajectory"
    path = checkpoint / "meta_000001.json"
    interrupted = json.loads(path.read_text())
    assert interrupted["training_schedule"]["finite_epoch_limit"] == 1
    assert interrupted["dataloader"]["states"][0]["finite_eof"]
    assert not interrupted["optimization_run"]["final_evaluation_complete"]

    monkeypatch.setenv("NANOCHAT_TEST_NO_TRAIN_READ", "1")
    result = base._run_training(["--device-type=cpu", "--model-tag=trajectory", "--resume-from-step=1"],
                                base_dir=root, send_signal=False, profile=False, offline=True)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-4000:]
    completed = json.loads(path.read_text())
    assert completed["checkpoint_id"] == interrupted["checkpoint_id"]
    assert completed["optimization_run"]["final_evaluation_complete"]
    events = [row for log in root.rglob("events.jsonl") for row in base._events(log.parent)]
    assert sum(row["event"] == "update" for row in events) == 1


def test_dpo_preflight_run_identity_and_exact_resume(tmp_path, monkeypatch):
    import sys
    from nanochat import run_identity
    from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from scripts import stage_train
    from test_checkpoint_manager import make_tokenizer, small_config

    monkeypatch.setattr(run_identity, "_git_revision", lambda _: None)
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype = "float32"
    config.sequence_len = 48
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GPT(config)
        model.init_weights()
    source = tmp_path / "source"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    for split, prompt in (("train", "first question"), ("validation", "held out question")):
        (tmp_path / split).write_text(json.dumps(dict(prompt=prompt, chosen="yes", rejected="no")))
    args = ["dpo", "--source-dir", str(source), "--source-step=0",
            "--train", str(tmp_path / "train"), "--validation", str(tmp_path / "validation"),
            "--steps=4", "--save-every=2", "--checkpoint-preflight", "--device=cpu"]

    def run(name, *, stop=False, resume=None, poison=False):
        directory = tmp_path / name
        argv = args + ["--output-dir", str(directory)]
        if resume is not None:
            argv += ["--resume", "--run-id", resume]
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", argv)
            if poison:
                from nanochat.training_routes import checkpoint_probe

                def fail(*_):
                    raise ValueError("fixture preflight readback failure")

                patch.setattr(checkpoint_probe, "probe_stage_checkpoint", fail)
                with pytest.raises(ValueError, match="preflight readback failure"):
                    stage_train.main("dpo")
                assert not list(directory.glob("meta_*.json")) and not (directory / "run_records").exists()
            elif stop:
                signals = stage_train.StopSignals()
                patch.setattr(stage_train, "StopSignals", lambda: signals)
                save = stage_train.save_checkpoint

                def interrupt(*a, **kw):
                    result = save(*a, **kw)
                    if a[1] == 2:
                        signals.requested = True
                    return result

                patch.setattr(stage_train, "save_checkpoint", interrupt)
                with pytest.raises(SystemExit) as error:
                    stage_train.main("dpo")
                assert error.value.code == 130
            else:
                stage_train.main("dpo")
        return directory

    run("failed", poison=True)
    full = run("full")
    resumed = run("resumed", stop=True)
    boundary = json.loads((resumed / "meta_000002.json").read_text())
    run("resumed", resume=boundary["run_identity"]["run_id"])
    left, right = [load_checkpoint(path, 4, torch.device("cpu"), load_optimizer=True)
                   for path in (full, resumed)]
    from test_base_four_step_resume import _exact
    _exact(left[:2], right[:2])
    assert right[2]["run_identity"]["run_id"] == boundary["run_identity"]["run_id"]
    assert right[2]["run_identity"]["attempt_id"] != boundary["run_identity"]["attempt_id"]


def test_indexer_conversion_is_seeded_and_only_changes_index_parameters(tmp_path, monkeypatch):
    import sys
    from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from scripts import indexer_train
    from test_checkpoint_manager import make_tokenizer, small_config

    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    src = tmp_path / "source"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"text": "abc def ghi jkl", "split": "train"}))
    rows = []
    for index, seed in enumerate((11, 11, 19)):
        out = tmp_path / f"arm-{index}"
        torch.manual_seed(27 + index)
        monkeypatch.setattr(sys, "argv", ["indexer", "--source-dir", str(src), "--source-step=0",
                             "--output-dir", str(out), "--data", str(data), "--device=cpu",
                             "--cuda-graph=off", "--convert-top-k=2", f"--conversion-seed={seed}"])
        indexer_train.run()
        state, _, metadata = load_checkpoint(out, 1, torch.device("cpu"), load_optimizer=False)
        assert metadata["indexer_conversion_seed"] == seed
        inherited = model.state_dict()
        torch.testing.assert_close({key: state[key] for key in inherited}, inherited, rtol=0, atol=0)
        rows.append({key: value for key, value in state.items() if key not in inherited})
    torch.testing.assert_close(rows[0], rows[1], rtol=0, atol=0)
    assert any(not torch.equal(original, rows[2][key]) for key, original in rows[0].items())
