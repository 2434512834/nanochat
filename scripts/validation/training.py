"""Process-isolated validation of training trajectories and curriculum transitions."""

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _exact(a, b, key):
    """Preserve dtype, container type and individual bits, including signed zero."""
    import torch

    _require(type(a) is type(b), f"{key}: different types")
    if isinstance(a, torch.Tensor):
        _require(a.shape == b.shape and a.dtype == b.dtype, f"{key}: different shape/dtype")
        _require(torch.isfinite(a).all().item(), f"{key}: nonfinite value")
        raw_a, raw_b = (t.contiguous().reshape(-1).view(torch.uint8) for t in (a, b))
        _require(torch.equal(raw_a, raw_b), f"{key}: tensor bits differ")
    elif isinstance(a, (list, tuple, dict)):
        _require(len(a) == len(b), f"{key}: length mismatch")
        if isinstance(a, dict):
            _require(a.keys() == b.keys(), f"{key}: keys differ")
        for i in a if isinstance(a, dict) else range(len(a)):
            _exact(a[i], b[i], f"{key}.{i}")
    elif isinstance(a, float):
        _require(math.isfinite(a) and struct.pack("!d", a) == struct.pack("!d", b),
                 f"{key}: {a} vs {b}")
    else:
        _require(a == b, f"{key}: values differ")


def _environment(ctx, directory):
    env = {k: v for k, v in os.environ.items()
           if k not in {"WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE"}
           and (not k.startswith("NANOCHAT_") or k.startswith("NANOCHAT_VALIDATION_"))}
    env.update(NANOCHAT_BASE_DIR=str(directory), VALIDATION_SEED=str(ctx.seed),
               PYTHONHASHSEED=str(ctx.seed % 2**32), CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCHDYNAMO_DISABLE="1",
               NANOCHAT_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_OFFLINE="1",
               NANOCHAT_DTYPE=DTYPES[ctx.dtype])
    if ctx.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _launch(ctx, name, command, env):
    path = ctx.output / (name + ".log")
    with path.open("xb") as out:
        exit_code = subprocess.run([sys.executable, *command], cwd=ROOT, env=env, timeout=ctx.timeout,
                                   stdout=out, stderr=subprocess.STDOUT).returncode
    if exit_code:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 1200))
            raise RuntimeError(f"{name} exited {exit_code}; {path}\n{stream.read().decode(errors='replace')}")


def _pytest(ctx, name, nodes):
    report = (ctx.output / (name + ".xml")).resolve()
    env = _environment(ctx, ctx.output / (name + "-base"))
    env.pop("PYTHONOPTIMIZE", None)
    # Fault injection and lifecycle fixtures are CPU-only, regardless of the trajectory device.
    env.update(CUDA_VISIBLE_DEVICES="", NANOCHAT_DTYPE="float32", NANOCHAT_RUN_SFT_TRAJECTORY="1")
    args = ["-m", "scripts.validation.training_worker", "--pytest", "-q", "-p", "no:cacheprovider",
            f"--junitxml={report}", *([] if ctx.continue_on_error else ["-x"]), *nodes]
    _launch(ctx, name, args, env)
    cases = ET.parse(report).findall(".//testcase")
    _require(cases and all(c.find("skipped") is None and c.find("failure") is None
                           and c.find("error") is None for c in cases), f"Incomplete pytest run: {report}")
    return len(cases)


def _prepare(directory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS

    data = directory / "dataset"
    texts = [f"训练文档 {i}。今天在杭州记录天气。" for i in range(64)]
    tokenizer = RustBPETokenizer.train_from_iterator(iter(texts), 256 + len(SPECIAL_TOKENS) + 8)
    for split, rows in (("train", texts), ("val", [f"验证文档 {i}。观察潮汐。" for i in range(16)])):
        folder = data / split
        folder.mkdir(parents=True)
        pq.write_table(pa.table({"text": rows}), folder / "tiny.parquet", row_group_size=4)
    for group in ("continuous", "split"):
        tokenizer.save(directory / group / "tokenizer")
    return data


def _norm(tensors, key):
    value = math.sqrt(sum(t.double().square().sum().item() for t in tensors if t is not None))
    _require(math.isfinite(value) and value > 0, f"invalid {key} norm {value}")
    return value


def _checkpoint(root):
    return root / "base_checkpoints" / "trajectory"


def _compare(ctx, roots):
    import torch
    from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, tokenizer_sha256

    rows = []
    targets = overflows = 0
    for step in range(1, 5):
        key = f"step-{step}"
        event, other = [torch.load(root / f"observed-{step}.pt", map_location="cpu", weights_only=True)
                        for root in roots]
        _exact(event, other, f"{key}.update")
        batches = event["batches"]
        retries = event["fp16_overflows"] - overflows
        overflows = event["fp16_overflows"]
        _require(event["step"] == step and retries >= 0 and len(batches) == 2 * (1 + retries),
                 f"{key}: accumulation window or retry mismatch")
        for i in range(retries):
            _exact(batches[2*i:2*i+2], batches[-2:], f"{key}.retry_{i}")
        valid = sum((y != -1).sum().item() for _, y, _ in batches[-2:])
        _require(valid == event["valid_targets"] > 0 and event["nominal_tokens"] == 128,
                 f"{key}: invalid supervision")
        _exact(event["loss_nats_sum"] / valid, event["loss_per_target"], f"{key}.loss")
        targets += valid
        left, right = [load_checkpoint_with_tokenizer(_checkpoint(root), step, "cpu", load_optimizer=True)
                       for root in roots]
        _require(left[0] and left[1]["state"], f"{key}: missing weights or optimizer state")
        _exact(left[0], right[0], f"{key}.weights")
        _exact(left[1], right[1], f"{key}.optimizer")
        _exact(tokenizer_sha256(left[3]), tokenizer_sha256(right[3]), f"{key}.tokenizer")
        for meta in (left[2], right[2]):
            policy = meta["training_policy"]["attention_preflight"]
            # Report path and creation timestamp identify the process, not the computation.
            for name in ("file", "timestamp"):
                _require(policy.pop(name), f"{key}: incomplete backend report")
            _require(policy["training_backend"] == "sdpa", f"{key}: attention mismatch")
            if step == 4:
                _require(meta["optimization_run"]["final_evaluation_complete"] is True,
                         "Final evaluation missing")
        for field in ("step", "training_schedule", "amp_scaler", "dataloader", "precision_policy",
                      "model_config", "training_policy", "optimizer_lr_policy",
                      "optimizer_group_initial_lrs", "validation_data_fingerprint", "tokenizer", "val_bpb"):
            _exact(left[2][field], right[2][field], f"{key}.{field}")
        for field in ("smooth_train_loss", "total_overflows", "cumulative_data_metrics",
                      "source_supervised_tokens", "domain_supervised_tokens", "rng_version", "torch_rng_states"):
            _exact(left[2]["loop_state"][field], right[2]["loop_state"][field], f"{key}.loop_state.{field}")
        meta = left[2]
        if step == 4:
            first = meta["validation_details"]["initial_validation"]
            _exact(first, right[2]["validation_details"]["initial_validation"], "initial validation")
            _require(first["fingerprint"] == meta["validation_data_fingerprint"]
                     and first["scored_bytes"] == meta["validation_details"]["scored_bytes"] > 0
                     and first["bpb"] > 0, "Validation sample identity changed")
        loop = meta["loop_state"]
        rng, = loop["torch_rng_states"]
        _require(loop["rng_version"] == 2 and rng["rank"] == 0 and all(rng[k] for k in ("cpu", "python", "numpy"))
                 and (rng["cuda"] is not None) == (ctx.device == "cuda"), f"{key}: incomplete RNG state")
        _require(meta["step"] == step and loop["cumulative_data_metrics"]["supervised_tokens"] == targets
                 and loop["total_overflows"] == overflows and meta["training_schedule"]["grad_accum_steps"] == 2
                 and meta["training_schedule"]["strict_replay"] is True, f"{key}: invalid counters")
        _require(meta["precision_policy"]["compute_dtype"] == DTYPES[ctx.dtype]
                 and bool(meta["amp_scaler"]) == (ctx.dtype == "fp16"), f"{key}: invalid precision state")
        rows.append(dict(step=step, loss=event["loss_per_target"], valid_targets=valid, retries=retries,
                         lr_multiplier=event["lr_multiplier"], learning_rates=event["learning_rates"],
                         gradient_norm=_norm(event["grads"], "gradient"),
                         update_norm=_norm(event["deltas"], "parameter update")))
    return rows


def resume(ctx):
    """Compare a full four-update plan to the same plan interrupted by SIGTERM."""
    from nanochat import checkpoint_manager as checkpoints

    if ctx.device == "cpu" and ctx.dtype != "fp32":
        return dict(status="BLOCKED", reason="BASE supports only FP32 on CPU", metrics={})
    directory = ctx.output.resolve() / "trajectory"
    directory.mkdir()
    dataset = _prepare(directory)
    roots = (directory / "continuous", directory / "split")
    args = [
        "-m", "scripts.validation.training_worker", f"--device-type={ctx.device}",
        f"--compute-dtype={DTYPES[ctx.dtype]}", "--attention-backend=sdpa", "--cuda-graph=off",
        "--depth=1", "--aspect-ratio=128", "--head-dim=64", "--attention=mha", "--window-pattern=L",
        "--max-seq-len=64", "--ffn-align=64", "--embedding-precision=C", "--device-batch-size=1",
        "--independent-documents", "--total-batch-size=128", "--num-iterations=4",
        "--packing-buffer-size=4", "--eval-every=4", "--eval-tokens=128",
        "--core-metric-every=-1", "--sample-every=-1", "--save-every=1",
        "--model-tag=trajectory", f"--dataset-path={dataset}", "--track-packed-refs",
        f"--model-seed={ctx.seed}", f"--data-shuffle-seed={ctx.seed}", "--warmup-steps=2",
        "--warmdown-ratio=.5", "--weight-decay=0", "--attention-dropout=.2", "--max-grad-norm=.1",
    ]
    for name, root, stop in (("continuous", roots[0], False), ("first-half", roots[1], True)):
        env = _environment(ctx, root)
        env.update(NANOCHAT_STRICT_REPLAY="1", VALIDATION_STOP_AFTER_TWO=str(int(stop)))
        _launch(ctx, name, args, env)
    split = _checkpoint(roots[1])
    _require(checkpoints.find_last_step(split, purpose="resume") == 2, "Missing step 2 boundary")
    boundary = checkpoints._verify_candidate_checkpoint(split, 2, purpose="resume")
    _require(boundary["optimization_run"]["status"] == "signal_stopped", "Expected a signal stop")
    env = _environment(ctx, roots[1])
    env.update(NANOCHAT_STRICT_REPLAY="1", VALIDATION_STOP_AFTER_TWO="0")
    _launch(ctx, "second-half", [*args, "--resume-from-step=2"], env)
    attempts = [json.loads((root / f"process-{last}.json").read_bytes())
                for root, last in ((roots[0], 4), (roots[1], 2), (roots[1], 4))]
    full, first, second = attempts
    _require([a["updates"] for a in attempts] == [[1, 2, 3, 4], [1, 2], [3, 4]]
             and [a["status"] for a in attempts] == ["complete", "signal_stopped", "complete"]
             and len({a["attempt_id"] for a in attempts}) == 3
             and first["run_id"] == second["run_id"] != full["run_id"]
             and first["resumed_from"] is full["resumed_from"] is None
             and second["resumed_from"] == boundary["checkpoint_id"], "Wrong restart lineage")
    rows = _compare(ctx, roots)
    with (ctx.output / "steps.json").open("x", encoding="utf8") as stream:
        json.dump(rows, stream, allow_nan=False, indent=2)
    faults = _pytest(ctx, "faults", [
        "tests/test_checkpoint_faults.py::test_enospc_after_preflight_preserves_previous_step_and_allows_retry",
        "tests/test_checkpoint_faults.py::test_missing_rank_shard_falls_back_only_for_automatic_resume",
        "tests/test_checkpoint_faults.py::test_quarantine_preserves_rejected_boundary_and_allows_republication",
        "tests/test_checkpoint_manager.py::test_v2_rejects_content_and_manifest_damage_before_deserialization",
        "tests/test_checkpoint_manager.py::test_incomplete_save_keeps_previous_step_discoverable_and_can_retry",
        "tests/test_checkpoint_manager.py::test_automatic_selection_does_not_hide_configuration_incompatibility",
        "tests/test_lifecycle_budget.py::test_sft_parent_verified_before_resume_or_reuse",
        "tests/test_validation_training.py::test_wrong_parent_checkpoint",
    ])
    return dict(status="PASS", comparison="bitwise", steps=rows, attempts=attempts,
                metrics=dict(updates=len(rows), valid_targets=sum(r["valid_targets"] for r in rows),
                             child_peak_cuda_bytes=max(a["peak_cuda_bytes"] for a in attempts)
                             if ctx.device == "cuda" else None,
                             loss=rows[-1]["loss"], checkpoint_fault_cases=faults))


# Keep node IDs explicit. A removed or renamed integration test must fail collection.
STAGES = {
    "tokenizer": ("test_tokenizer.py::test_encode_decode_roundtrip",
                  "test_checkpoint_manager.py::test_weights_reject_compatible_size_with_different_tokenizer"),
    "base": ("test_base_signal_resume.py::test_base_sigterm_saves_one_boundary_then_resumes_same_two_step_plan",),
    "indexer": ("test_indexer_observer.py::test_indexer_only",),
    "mid": ("test_frontier_mid_sft.py::test_mid_real_update_and_repetition_gate[cpu]",),
    "cpt": ("test_stage_training.py::test_interrupted_cpt_resumes_with_identical_weights",),
    "sft": ("test_sft_trajectory.py::test_sft_uninterrupted_and_process_resumed_two_updates_are_identical",),
    "reasoning_sft": ("test_reasoning_protocol.py::test_render_labels_body_format_end_and_tool_provenance",
                      "test_reasoning_corpus.py::test_bound_loader_refuses_modified_bytes_without_touching_the_other_bundle"),
    "cold_start": ("test_reasoning_loop.py::test_cold_real_update",),
    "distill": ("test_completion_training.py::test_stage_entry_and_resume[distill_train-False-0-False-0]",),
    "reward": ("test_online_reward.py::test_online", "test_online_reward.py::test_rewards"),
    "dpo": ("test_completion_training.py::test_stage_entry_and_resume[chat_dpo-False-0-False-0]",
            "test_completion_training.py::test_stage_entry_and_resume[chat_dpo-True-0-False-0]"),
    "rlvr": ("test_reward_system.py::test_dapo_update",),
    "agent": ("test_agent_environments.py::test_agent_training_step",),
    "continual": ("test_continual.py::test_cross_stage", "test_continual.py::test_recovery_and_best"),
    "evaluation": ("test_stage_training.py::test_pipeline_halts_on_failed_gate_and_reuses_accepted_checkpoint",
                   "test_cycle_gates.py::test_stage_metrics_require_valid_measurements_and_direction",
                   "test_fixed_eval.py::test_pinned_suite_exact_overlap_and_domain_reports"),
}


def _selection(value):
    keys = [s.strip().lower() for s in value.split(",")]
    if keys == ["all"]:
        return list(STAGES)
    _require(len(keys) == len(set(keys)) and set(keys) <= STAGES.keys(),
             f"Expected unique stages chosen from {', '.join(STAGES)}")
    return keys


def _reasoning(ctx):
    """A compiled training/dev bundle and two real supervised chat updates."""
    import torch
    from data.reasoning_corpus import load_split, write_corpus
    from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint_with_tokenizer
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.model_config import bind_model_config
    from nanochat.tokenizer import RustBPETokenizer

    root = ctx.output.resolve() / "reasoning"
    root.mkdir()
    data = root / "development"
    write_corpus(data, root / "sealed", train_count=12, dev_count=8, test_count=12, seed=ctx.seed)
    rows = load_split(data, "train")
    texts = [message["content"] if isinstance(message["content"], str) else
             "".join(part["text"] for part in message["content"])
             for row in rows for message in row["messages"]]
    tokenizer = RustBPETokenizer.train_from_iterator(iter(texts), 512)
    torch.manual_seed(ctx.seed)
    cfg = GPTConfig(sequence_len=256, vocab_size=tokenizer.get_vocab_size(), n_layer=1, n_head=2,
                    n_kv_head=2, n_embd=128, ffn_hidden_dim=256, window_pattern="L",
                    embedding_precision="C", compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    source = root / "base_checkpoints" / "reasoning"
    save_checkpoint(source, 0, model.state_dict(), None, {
        **bind_model_config(cfg), "user_config": {"unembedding_lr": .004},
        "base_lr_scale": .03125, "training_schedule": {"total_batch_size": 512},
    }, tokenizer=tokenizer)
    _launch(ctx, "reasoning-sft", [
        "-m", "scripts.chat_sft", "--device-type=cpu", "--attention-backend=sdpa",
        "--model-tag=reasoning", "--model-step=0", f"--reasoning-corpus={data}",
        "--max-seq-len=256", "--device-batch-size=1", "--total-batch-size=256",
        "--num-iterations=2", "--eval-every=-1", "--eval-tokens=2048", "--timing-warmup-steps=0",
        "--chatcore-every=-1", "--save-every=1", "--load-optimizer=0", "--min-val-examples=1",
        "--min-val-targets=1", "--min-val-task-examples=1", f"--sft-shuffle-seed={ctx.seed}",
    ], _environment(ctx, root))
    previous = model.state_dict()
    targets = 0
    for step in (1, 2):
        weights, optimizer, meta, _ = load_checkpoint_with_tokenizer(
            root / "chatsft_checkpoints" / "reasoning", step, "cpu", load_optimizer=True)
        state = meta["sft_resume"]
        _require(state["committed_targets"] > targets and math.isfinite(state["smooth_train_loss"])
                 and optimizer["state"], f"Reasoning SFT lacks training evidence at {step}")
        _norm((v.double() - previous[k].double() for k, v in weights.items()), "SFT update")
        targets, previous = state["committed_targets"], weights
    return targets


def lifecycle(ctx):
    stages = _selection(ctx.stages)
    if ctx.evidence is not None:
        from scripts.validation.training_evidence import audit_cycle
        return audit_cycle(ctx.evidence, stages)
    if ctx.formal:
        return dict(status="BLOCKED", reason="Formal lifecycle requires --evidence RUN_DIR", metrics={})
    if (ctx.device, ctx.dtype) != ("cpu", "fp32"):
        return dict(status="BLOCKED", reason="Lifecycle fixtures require CPU FP32", metrics={})
    nodes = ["tests/" + node for stage in stages for node in STAGES[stage]]
    metrics = dict(stages=len(stages), cases=_pytest(ctx, "stage-tests", nodes))
    if "reasoning_sft" in stages:
        metrics["reasoning_targets"] = _reasoning(ctx)
    if set(stages) == STAGES.keys():
        directory = ctx.output.resolve() / "curriculum"
        _launch(ctx, "curriculum", ["-m", "scripts.lifecycle_smoke", str(directory)],
                _environment(ctx, ctx.output.resolve() / "curriculum-cache"))
        from scripts.validation.training_evidence import audit_cycle
        chain = audit_cycle(directory / "run", ["tokenizer", "base", "indexer", "mid", "sft",
                                                "cold_start", "distill", "dpo", "evaluation"])
        metrics["promotions"] = chain["metrics"]["promotions"]
        _require(not chain["missing_stages"], f"Missing curriculum stages: {chain['missing_stages']}")
    return dict(status="PASS", scope="CPU FP32 diagnostic fixtures", metrics=metrics, stages=stages,
                nodes=nodes, formal_acceptance="NOT VERIFIED")
