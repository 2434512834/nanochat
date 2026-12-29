"""Train a separate short keyed-retrieval experiment on real text backgrounds."""

import argparse
import json
import math
from pathlib import Path
import random

import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.common import resolve_precision_policy
from nanochat.model_config import bind_model_config
from nanochat.tokenizer import tokenizer_sha256
from scripts.bench_data_context import _background, _cases, _evaluate, _input, _token_pool


LENGTH = 128
DEPTHS = (0.0625, 0.5, 0.9375)
NEAR_DEPTHS = (0.75, 0.875, 0.9375)
DISTRACTORS = 2
FIXED_SEED = 43


def _training_pool(pool, reserved_ids, size, rng):
    candidates = [token for token in pool if token not in reserved_ids]
    if not DISTRACTORS + 2 <= size <= len(candidates) - DISTRACTORS - 2:
        raise ValueError("Training pool must fit each case and leave independent tokens outside the fixed probes")
    return sorted(rng.sample(candidates, size))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--background-parquet", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--pool-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=2677)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args(argv)
    if args.steps < 4 or args.batch_size < 4 or not 0 < args.lr < math.inf:
        parser.error("Require at least four steps, four cases per batch and a finite positive learning rate")
    args.work.mkdir(parents=True)
    device = torch.device("cpu")
    model, tokenizer, meta = build_model(args.checkpoint_dir, args.checkpoint_step, device, "eval",
                                         attention_backend="sdpa",
                                         precision_policy=resolve_precision_policy(device, "float32"))
    if meta["checkpoint_id"] != args.checkpoint_id:
        raise ValueError("Loaded checkpoint ID differs from the requested parent")
    model.context_policy.check_sequence_len(LENGTH, model=model, purpose="keyed retrieval training")
    background, identity = _background(args.background_parquet, tokenizer)
    pool = _token_pool(tokenizer)
    keys, values = pool[::2], pool[1::2]
    fixed = _cases(background, LENGTH, DEPTHS, FIXED_SEED, keys, values, DISTRACTORS, 3)
    rng = random.Random(args.seed)
    fixed_keys = {row[1] for case in fixed for row in case["records"]} | {case["alternate_key"] for case in fixed}
    fixed_values = {row[2] for case in fixed for row in case["records"]} | {case["alternate_value"] for case in fixed}
    training_keys = _training_pool(keys, fixed_keys, args.pool_size, rng)
    training_values = _training_pool(values, fixed_values, args.pool_size, rng)
    marker = tokenizer.get_bos_token_id()
    baseline = _evaluate(model, background, fixed, LENGTH, marker, device)
    training = {"parent_checkpoint_id": meta["checkpoint_id"], "tokenizer_sha256": tokenizer_sha256(tokenizer),
                "used_keys": training_keys, "used_values": training_values, "steps": args.steps,
                "seed": args.seed, "training_background": identity, "length": LENGTH, "fixed_seed": FIXED_SEED,
                "reserved_fixed_keys": sorted(fixed_keys), "reserved_fixed_values": sorted(fixed_values),
                "distractors": DISTRACTORS, "warmup_depths": NEAR_DEPTHS, "training_depths": DEPTHS,
                "warmup_updates": args.steps // 4, "batch_size": args.batch_size, "learning_rate": args.lr}
    (args.work / "plan.json").write_text(json.dumps(training, indent=2) + "\n", encoding="utf-8")
    torch.manual_seed(args.seed)
    weights = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = model.setup_optimizer(unembedding_lr=args.lr, embedding_lr=args.lr, matrix_lr=args.lr,
                                      scalar_lr=args.lr, weight_decay=0.)
    model.train()
    with torch.compiler.set_stance("force_eager"), (args.work / "updates.jsonl").open("x", encoding="utf-8") as log:
        for step in range(args.steps):
            depths = NEAR_DEPTHS if step < training["warmup_updates"] else DEPTHS
            case_seed = rng.getrandbits(63)
            cases = _cases(background, LENGTH, depths, case_seed, training_keys, training_values,
                           DISTRACTORS, args.batch_size)
            rows = [_input(background, LENGTH, case, marker, device) for case in cases]
            inputs = torch.stack([tokens for tokens, _, _ in rows])
            targets = torch.full_like(inputs, -1)
            targets[:, -1] = torch.tensor([expected for _, _, expected in rows], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(inputs, targets)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite retrieval training loss at update {step + 1}")
            loss.backward()
            optimizer.step()
            row = {"step": step + 1, "case_seed": case_seed, "loss": float(loss.detach()),
                   "global_grad_norm": optimizer.last_step_stats["global_grad_norm"],
                   "fixed_cases": 0, "supervised_targets": len(cases)}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if step % 32 == 0:
                log.flush()

    changed = any(not torch.equal(parameter, before)
                  for parameter, before in zip(model.parameters(), weights, strict=True))
    if not changed:
        raise ValueError("Retrieval updates did not change any parameter")
    checkpoint = args.work / "checkpoint"
    checkpoint_id = save_checkpoint(checkpoint, args.steps, model.state_dict(), None,
                                    {**bind_model_config(model.config), "retrieval_training": training},
                                    tokenizer=tokenizer)
    model.eval()
    fresh = _cases(background, LENGTH, DEPTHS, rng.getrandbits(63), training_keys, training_values, DISTRACTORS, 30)
    result = {"checkpoint_id": checkpoint_id, "checkpoint_dir": str(checkpoint), "checkpoint_step": args.steps,
              "training": training, "parameter_changed": changed, "fixed_before": baseline,
              "fixed_after": _evaluate(model, background, fixed, LENGTH, marker, device),
              "fresh_cases_using_training_token_pool": _evaluate(model, background, fresh, LENGTH, marker, device)}
    (args.work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
