"""Print a read-only JSON summary of an explicit Base, SFT, or RL checkpoint."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import sys

import torch

from nanochat.checkpoint_manager import (
    CHECKPOINT_FAMILIES, model_config_from_checkpoint, read_checkpoint_summary_data,
)
from nanochat.checkpoint_selection import resolve_checkpoint
from nanochat.gpt import GPT
from nanochat.training_config import accumulation_plan
from nanochat.training_routes.admission import parse_training_row
from nanochat.training.sft_validation import validate_sft_final_eval_report


def summarize_checkpoint(run_dir, stage, model_tag, step, *, checkpoint_id=None):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", model_tag) or step < 0:
        raise ValueError("Choose a valid model tag and a nonnegative checkpoint step")
    selected = resolve_checkpoint(run_dir / CHECKPOINT_FAMILIES[stage], source=stage, purpose="diagnostic",
                                  model_tag=model_tag, step=step, checkpoint_id=checkpoint_id)
    directory = selected.directory
    meta, saved_groups = read_checkpoint_summary_data(directory, step)
    if meta != selected.metadata:
        raise ValueError("Checkpoint changed during inspection")
    config = model_config_from_checkpoint(meta)
    dtype = meta.get("precision_policy", {}).get("compute_dtype", config.compute_dtype)
    with torch.device("meta"), redirect_stdout(sys.stderr):
        model = GPT(config)

    sft = meta.get("sft_resume", {})
    rl = meta.get("rl_resume", {})
    user = meta.get("user_config", {})
    schedule = meta.get("training_schedule", {})
    batch_size = meta.get("device_batch_size", user.get("device_batch_size"))
    total_batch = schedule.get("total_batch_size", meta.get("total_batch_size", user.get("total_batch_size")))
    grad_accum = schedule.get("grad_accum_steps")
    sft_config = sft.get("config", {})
    if stage == "sft" and sft_config:
        batch_size = sft_config.get("device_batch_size", batch_size)
        total_batch = sft_config.get("total_batch_size", total_batch)
        shape = (total_batch, batch_size, sft_config.get("max_seq_len"), sft_config.get("world_size"))
        if all(type(value) is int and value > 0 for value in shape):
            _, _, grad_accum = accumulation_plan(*shape)

    groups = saved_groups or sft.get("optimizer_groups") or [
        {"initial_lr": rate} for rate in meta.get("optimizer_group_initial_lrs", [])
    ]
    rates = [{"group": index, "kind": group.get("kind"), "initial_lr": group.get("initial_lr"),
              "saved_lr": group.get("lr"), "weight_decay": group.get("weight_decay")}
             for index, group in enumerate(groups)]

    states = meta.get("dataloader", {}).get("states") or []
    train_signature = states[0].get("config", {}).get("dataset_signature") if states else None
    dataset_sha = sft.get("data_fingerprint") or rl.get("data_fingerprint") or meta.get("campaign_dataset_sha256")
    validation_step = (sft.get("early_stop_state") or {}).get("last_evaluation_step") if stage == "sft" else step
    metrics = None
    status = (meta.get("optimization_run") or {}).get("status", meta.get("run_status"))
    if meta.get("val_bpb") is not None:
        metrics = {"step": validation_step, "bpb": meta["val_bpb"],
                   "details": meta.get("val_sft_metrics") or meta.get("validation_details")}
    if stage == "sft":
        report_path = directory / f"sft_eval_{step:06d}.json"
        if report_path.is_file():
            report = parse_training_row(report_path.read_text(encoding="utf-8"))
            validate_sft_final_eval_report(report, step, meta.get("checkpoint_id"), metadata=meta)
            status = report.get("status")
            metrics = {"step": step, "bpb": (report.get("validation") or {}).get("bpb"),
                       "details": report.get("validation"), "chatcore": report.get("chatcore"),
                       "test": report.get("test")}

    return {
        "checkpoint_id": meta.get("checkpoint_id"), "checkpoint_dir": str(directory.resolve()),
        "source_checkpoint_id": meta.get("source_checkpoint_id"), "model_tag": model_tag,
        "status": status, "sft_parent": meta.get("sft_parent"),
        "stage": stage, "global_step": step, "model_parameters": model.num_scaling_params()["total"],
        "vocab_size": config.vocab_size, "context_length": config.sequence_len,
        "train_context_length": sft_config.get("max_seq_len", meta.get("context_policy", {}).get("train_context_len")),
        "attention_type": ("MHA" if config.n_head == config.n_kv_head else
                           "MQA" if config.n_kv_head == 1 else "GQA"),
        "attention_backend": (meta.get("training_policy", {}).get("attention_backend")
                              or sft_config.get("actual_attention_backend") or rl.get("attention_backend")),
        "window_pattern": config.window_pattern, "ffn_activation": config.ffn_activation,
        "ffn_hidden_dim": config.ffn_hidden_dim, "compute_dtype": dtype,
        "device_batch_size": batch_size, "total_batch_size": total_batch, "grad_accum_steps": grad_accum,
        "rl_examples_per_step": rl.get("config", {}).get("examples_per_step"),
        "learning_rate_groups": rates, "optimizer_type": sorted({group["kind"] for group in rates if group["kind"]}),
        "dataset_sha256": dataset_sha, "campaign_dataset_sha256": meta.get("campaign_dataset_sha256"),
        "train_dataset_signature": train_signature,
        "validation_dataset_fingerprint": meta.get("validation_data_fingerprint") or rl.get("eval_data_fingerprint"),
        "tokenizer_sha256": meta.get("tokenizer", {}).get("sha256"), "validation_metrics": metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=CHECKPOINT_FAMILIES, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--checkpoint-id", help="Require the inspected checkpoint to have this ID")
    args = parser.parse_args(argv)
    try:
        summary = summarize_checkpoint(args.run_dir, args.stage, args.model_tag, args.step,
                                       checkpoint_id=args.checkpoint_id)
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
