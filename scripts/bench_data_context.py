"""Measure synthetic long-context execution or evaluate a frozen keyed-retrieval checkpoint."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from data.parquet.quality import sha256_file
from nanochat.checkpoint_manager import build_model, model_config_from_checkpoint, save_checkpoint
from nanochat.common import resolve_precision_policy
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, load_model_config_json
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256


def _background(path, tokenizer):
    digest = sha256_file(path)
    with pq.ParquetFile(path) as file:
        table = file.read(columns=["text"])
    if table.num_rows != 1 or not isinstance(text := table.column("text")[0].as_py(), str) or not text.strip():
        raise ValueError(f"Expected one nonempty text document in {path}")
    if digest != sha256_file(path):
        raise ValueError(f"Retrieval background changed while reading {path}")
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    return tokens, {
        "path": str(path.resolve()), "parquet_sha256": digest,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "tokens": len(tokens),
    }


def _token_pool(tokenizer):
    """Use actual, printable ordinary token IDs from the bound tokenizer."""
    special = {tokenizer.encode_special(name) for name in tokenizer.get_special_tokens()}
    pool = []
    for token in range(tokenizer.get_vocab_size()):
        if token in special:
            continue
        try:
            text = tokenizer.decode_single_token_bytes(token).decode("utf-8")
        except UnicodeDecodeError:
            continue
        if text.isprintable() and text.strip():
            pool.append(token)
    return pool


def _case(positions, identities, length, depth, keys, values, distractors, allowed_pairs=None):
    target_offset = min(int(length * depth), length - 5)
    available = range(0, length - 4, 3)
    # Grid locations are disjoint from one another. Omit those intersecting
    # the requested target location before adding other keyed records.
    if distractors > len(available) - 2:
        raise ValueError("Too many distractors for the available context")
    zones = []
    while len(zones) < distractors:
        location = positions.choice(available)
        if location not in zones and abs(location - target_offset) >= 3:
            zones.append(location)
    if allowed_pairs is None:
        selected_keys = identities.sample(keys, distractors + 2)
        selected_values = identities.sample(values, distractors + 2)
    else:
        pairs = []
        remaining = list(allowed_pairs)
        for _ in range(distractors + 1):
            key, value = identities.choice(remaining)
            pairs.append((key, value))
            remaining = [(k, v) for k, v in remaining if k != key and v != value]
        selected_keys, selected_values = map(list, zip(*pairs, strict=True))
        key, value = pairs[0]
        selected_keys.append(identities.choice([k for k, v in allowed_pairs
                                               if v == value and k not in selected_keys]))
        selected_values.append(identities.choice([v for k, v in allowed_pairs
                                                 if k == key and v not in selected_values]))
    records = [[position, key, value] for position, key, value in
               zip([target_offset, *zones], selected_keys[:-1], selected_values[:-1], strict=True)]
    return {"depth": depth, "target_offset": target_offset, "key": selected_keys[0],
            "expected": selected_values[0], "records": records,
            "alternate_key": selected_keys[-1], "alternate_value": selected_values[-1]}


def _input(background, length, case, marker, device, control=None):
    start = case["background_offset"]
    tokens = background[start:start + length].to(device, copy=True)
    key, expected = case["key"], case["expected"]
    for index, (position, record_key, value) in enumerate(case["records"]):
        if index == 0:
            if control == "removed_target":
                continue
            if control == "same_key_new_value":
                value = expected = case["alternate_value"]
            if control == "same_value_new_key":
                record_key = key = case["alternate_key"]
        tokens[position:position + 3] = torch.tensor((marker, record_key, value), device=device)
    if control == "switch_query":
        _, key, expected = case["records"][1]
    tokens[-2:] = torch.tensor((marker, key), device=device)
    return tokens, key, expected


def _cases(background, length, depths, seed, keys, values, distractors, samples, *, allowed_pairs=None):
    if len(background) < length:
        raise ValueError(f"Background has {len(background)} tokens, shorter than requested {length}")
    identities = random.Random(seed)
    positions = random.Random(f"positions:{seed}")
    cases = []
    for index in range(samples):
        case = _case(positions, identities, length, depths[index % len(depths)],
                     keys, values, distractors, allowed_pairs)
        case["background_offset"] = positions.randrange(len(background) - length + 1)
        cases.append(case)
    return cases


@torch.inference_mode()
def _evaluate(model, background, cases, length, marker, device, controls=()):
    started = time.perf_counter()
    scores = []
    controls_results = []
    for case in cases:
        for control in (None, *controls):
            tokens, key, expected = _input(background, length, case, marker, device, control)
            logits = model(tokens.unsqueeze(0), logits_mode="last").reshape(-1).float()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits in keyed retrieval")
            predicted = int(logits.argmax())
            row = {**case, "query_key": key, "expected_at_query": expected,
                   "predicted": predicted, "expected_probability": float(logits.softmax(0)[expected]),
                   "correct": predicted == expected if control != "removed_target" else None}
            if control is None:
                scores.append(row)
            else:
                controls_results.append({**row, "control": control})
    hits = sum(item["correct"] for item in scores)
    depth_results = {}
    for item in scores:
        depth = depth_results.setdefault(str(item["depth"]), {"hits": 0, "count": 0})
        depth["hits"] += item["correct"]
        depth["count"] += 1
    return {"hits": hits, "count": len(scores), "accuracy": hits / len(scores), "by_depth": depth_results,
            "cases": scores, "controls": controls_results, "seconds": time.perf_counter() - started}


def _memorize(model, tokenizer, meta, background, background_identity, cases, args, marker, device):
    """Supervise only the queried value on a fixed three-example training set."""
    if args.memorize_work.exists():
        raise FileExistsError(args.memorize_work)
    args.memorize_work.mkdir(parents=True)
    rows = [_input(background, args.lengths[0], case, marker, device) for case in cases]
    inputs = torch.stack([tokens for tokens, _, _ in rows])
    targets = torch.full_like(inputs, -1)
    targets[:, -1] = torch.tensor([expected for _, _, expected in rows], device=device)
    weights_before = {name: value.detach().clone() for name, value in model.named_parameters()}
    initial = _evaluate(model, background, cases, args.lengths[0], marker, device)
    torch.manual_seed(args.fixed_seed)
    model.train()
    optimizer = model.setup_optimizer(
        unembedding_lr=args.memorize_lr, embedding_lr=args.memorize_lr,
        matrix_lr=args.memorize_lr, scalar_lr=args.memorize_lr, weight_decay=0.,
    )
    losses, gradients = [], []
    for step in range(args.memorize_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, targets)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite retrieval training loss at update {step + 1}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        gradients.append(optimizer.last_step_stats["global_grad_norm"])
    changed = any(not torch.equal(param, weights_before[name]) for name, param in model.named_parameters())
    if not changed:
        raise ValueError("Retrieval updates did not change any parameter")
    model.eval()
    evidence = {
        "parent_checkpoint_id": meta["checkpoint_id"], "steps": args.memorize_steps,
        "used_keys": sorted({entry[1] for case in cases for entry in case["records"]}),
        "used_values": sorted({entry[2] for case in cases for entry in case["records"]}),
        "training_background": background_identity, "seed": args.fixed_seed,
    }
    save_checkpoint(args.memorize_work / "checkpoint", args.memorize_steps, model.state_dict(), None,
                    {**bind_model_config(model.config), "retrieval_training": evidence}, tokenizer=tokenizer)
    report = {"updates": len(losses), "losses": losses, "gradient_norms": gradients,
              "fixed_hits_before_training": initial["hits"], "evidence": evidence, "parameter_changed": changed,
              "supervised_targets_per_update": len(cases), "work": str(args.memorize_work)}
    (args.memorize_work / "training.json").write_text(
        json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    return report


def real_recall_probe(args):
    """Run frozen checkpoint evaluation with a short-context admission gate."""
    device = torch.device(args.device)
    precision = resolve_precision_policy(device, args.compute_dtype) if args.compute_dtype else None
    with redirect_stdout(sys.stderr):
        model, tokenizer, meta = build_model(args.checkpoint_dir, args.checkpoint_step, device, "eval",
                                             attention_backend=args.attention_backend, precision_policy=precision)
    if args.checkpoint_id is not None and args.checkpoint_id != meta["checkpoint_id"]:
        raise ValueError("Checkpoint ID conflicts with the requested checkpoint")
    if args.model_config is not None:
        config = load_model_config_json(args.model_config)
        expected = bind_model_config(config)["model_config_sha256"]
        actual = bind_model_config(model_config_from_checkpoint(meta))["model_config_sha256"]
        if expected != actual:
            raise ValueError("Declared model configuration differs from the checkpoint")
    if args.tokenizer is not None:
        supplied = (RustBPETokenizer.from_directory(args.tokenizer) if args.tokenizer.is_dir()
                    else RustBPETokenizer.from_snapshot_bytes(args.tokenizer.read_bytes()))
        if tokenizer_sha256(supplied) != tokenizer_sha256(tokenizer):
            raise ValueError("Declared tokenizer differs from the checkpoint")
    fixed_background, fixed_identity = _background(args.background_parquet, tokenizer)
    held_background, held_identity = _background(args.held_out_parquet, tokenizer)
    if fixed_identity["text_sha256"] == held_identity["text_sha256"]:
        raise ValueError("Fixed and held-out backgrounds require distinct documents")
    test_path = getattr(args, "test_background_parquet", None)
    independent_background, independent_identity = held_background, held_identity
    if test_path is not None:
        independent_background, independent_identity = _background(test_path, tokenizer)
        if independent_identity["text_sha256"] in {fixed_identity["text_sha256"], held_identity["text_sha256"]}:
            raise ValueError("Independent test background must differ from both fixed and held-out documents")
    previous_training = meta.get("retrieval_training", {})
    training_background = previous_training.get("training_background", {}).get("text_sha256")
    if training_background in {held_identity["text_sha256"], independent_identity["text_sha256"]}:
        raise ValueError("Held-out or independent test background occurs in this checkpoint's retrieval training")
    pool = _token_pool(tokenizer)
    keys, values = pool[::2], pool[1::2]
    if min(len(keys), len(values)) < args.distractors + len(args.depths) + 2:
        raise ValueError("Tokenizer has too few printable ordinary tokens for distinct keys and values")
    marker = tokenizer.get_bos_token_id()
    controls = ("same_key_new_value", "same_value_new_key", "removed_target")
    if args.distractors:
        controls += ("switch_query",)
    first = args.lengths[0]
    model.context_policy.check_sequence_len(first, model=model, purpose="keyed retrieval")
    fixed_cases = _cases(fixed_background, first, args.depths, args.fixed_seed, keys, values,
                         args.distractors, 3)
    fixed_keys = {entry[1] for case in fixed_cases for entry in case["records"]}
    fixed_values = {entry[2] for case in fixed_cases for entry in case["records"]}
    fixed_keys.update(case["alternate_key"] for case in fixed_cases)
    fixed_values.update(case["alternate_value"] for case in fixed_cases)
    fixed_keys.update(previous_training.get("used_keys", []))
    fixed_values.update(previous_training.get("used_values", []))
    eval_keys = [key for key in keys if key not in fixed_keys]
    eval_values = [value for value in values if value not in fixed_values]
    if min(len(eval_keys), len(eval_values)) < args.distractors + 2:
        raise ValueError("Tokenizer has too few disjoint tokens for held-out probes")
    original_id = meta["checkpoint_id"]
    training = None
    if args.memorize_work is not None:
        with redirect_stdout(sys.stderr), torch.compiler.set_stance("force_eager"):
            training = _memorize(model, tokenizer, meta, fixed_background, fixed_identity,
                                 fixed_cases, args, marker, device)
        with redirect_stdout(sys.stderr):
            model, tokenizer, meta = build_model(args.memorize_work / "checkpoint",
                                                 args.memorize_steps, device, "eval",
                                                 attention_backend=args.attention_backend,
                                                 precision_policy=precision)
    model.eval()
    pair_plan = previous_training.get("pair_protocol")
    same_pool_test = None
    if pair_plan == 1:
        from scripts.train_retrieval_curriculum import pair_partitions, pair_hash
        if training is not None or test_path is None:
            raise ValueError("Frozen retrieval acceptance requires an independent test background")
        splits = pair_partitions(previous_training["used_keys"], previous_training["used_values"],
                                 previous_training["pair_seed"])
        if {name: pair_hash(pairs) for name, pairs in splits.items()} != previous_training["pair_hashes"]:
            raise ValueError("Retrieval checkpoint pair partition differs from its training plan")
        same_pool_test = splits["test"]
    for length in args.lengths:
        model.context_policy.check_sequence_len(length, model=model, purpose="keyed retrieval")
        fixed_cases = _cases(fixed_background, length, args.depths, args.fixed_seed, keys, values,
                             args.distractors, 3)
        held_cases = _cases(held_background, length, args.depths, args.held_out_seed, eval_keys, eval_values,
                            args.distractors, 3)
        independent_cases = _cases(independent_background, length, args.depths, args.sample_seed, eval_keys, eval_values,
                                   args.distractors, args.samples)
        fixed = _evaluate(model, fixed_background, fixed_cases, length, marker, device,
                          controls if length == first else ())
        held = _evaluate(model, held_background, held_cases, length, marker, device)
        independent = _evaluate(model, independent_background, independent_cases, length, marker, device,
                                controls if same_pool_test is not None else ())
        passed = (fixed["hits"] == held["hits"] == 3 and independent["accuracy"] >= args.min_accuracy)
        extra = {}
        if same_pool_test is not None:
            cases = _cases(independent_background, length, args.depths, args.sample_seed,
                           previous_training["used_keys"], previous_training["used_values"],
                           args.distractors, args.samples, allowed_pairs=same_pool_test)
            same_pool = _evaluate(model, independent_background, cases, length, marker, device, controls)
            results = independent["controls"] + same_pool["controls"]
            by_control = {
                name: [row for row in results if row["control"] == name]
                for name in controls
            }
            accuracy = {name: sum(row["correct"] for row in rows) / len(rows)
                        for name, rows in by_control.items() if name != "removed_target"}
            removed = by_control["removed_target"]
            residual = sum(row["expected"] == row["predicted"] for row in removed) / len(removed)
            passed = (passed and same_pool["accuracy"] >= args.min_accuracy
                      and all(value >= args.min_accuracy for value in accuracy.values()) and residual <= .10)
            extra = dict(same_pool_unseen_pairs=same_pool, counterfactual_accuracy=accuracy,
                         removed_target_old_answer_rate=residual)
        yield {"length": length, "checkpoint_id": meta["checkpoint_id"], "checkpoint_step": meta["step"],
               "parent_checkpoint_id": original_id if training else None, "checkpoint_model_config": meta["model_config"],
               "model_config_sha256": meta["model_config_sha256"], "tokenizer_sha256": tokenizer_sha256(tokenizer),
               "fixed_background": fixed_identity, "held_out_background": held_identity,
               "independent_background": independent_identity,
               "fixed_seed": args.fixed_seed, "held_out_seed": args.held_out_seed,
               "sample_seed": args.sample_seed, "fixed_hits": fixed["hits"], "held_out_hits": held["hits"],
               "fixed": fixed, "held_out": held, "independent": independent,
               "uniform_value_baseline": 1 / len(eval_values), "minimum_accuracy": args.min_accuracy,
               "memorization_training": training if length == first else None,
               "attention_backend": model.attention_backend,
               "recurrent_backends": [getattr(block.attn, "last_gdn_backend", None) for block in model.transformer.h],
               "passed": passed, **extra}
        if not passed:
            raise ValueError(f"Frozen checkpoint did not meet keyed retrieval criteria at length {length}")


@torch.inference_mode()
def recall_probe(model, length, device, *, seed=43):
    model.eval()
    results = []
    generator = torch.Generator(device=device).manual_seed(seed)
    for index, offset in enumerate((length // 16, length // 2,
                                    min(length * 15 // 16, length - 5))):
        key = int(torch.randint(1, 32, (), device=device, generator=generator))
        expected = int(torch.randint(1, 32, (), device=device, generator=generator))
        tokens = torch.randint(32, 63, (1, length), device=device, generator=generator)
        tokens[0, offset:offset + 3] = torch.tensor([63, key, expected], device=device)
        tokens[0, -2:] = torch.tensor([63, key], device=device)
        logits = model(tokens, logits_mode="last").reshape(1, -1)
        loss = F.cross_entropy(logits.float(), torch.tensor([expected], device=device))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite recall loss")
        results.append({"offset": offset, "seed": seed, "key": key, "expected": expected,
                        "predicted": int(logits.argmax()), "loss": float(loss)})
    return results


@torch.inference_mode()
def packed_tail_error(model, inputs, document_ids):
    """Compare every hidden position of the isolated tail with a separate forward."""
    model.eval()
    midpoint = inputs.size(1) // 2
    packed = model(inputs, document_ids=document_ids, logits_mode="hidden")[:, midpoint:].contiguous()
    independent = model(inputs[:, midpoint:].contiguous(), logits_mode="hidden")
    torch.testing.assert_close(packed, independent, atol=2e-3, rtol=3e-2)
    return float((packed.float() - independent.float()).abs().max())


def benchmark(length, device, *, packed=False):
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)
    config = GPTConfig(sequence_len=length, vocab_size=64, n_embd=64, n_layer=1,
                       n_head=1, n_kv_head=1, attention_variant="gdn", compute_dtype="bfloat16")
    with torch.device(device):
        model = GPT(config)
        model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    optimizer = model.setup_optimizer(unembedding_lr=1e-4, embedding_lr=1e-4,
                                      matrix_lr=1e-4, scalar_lr=1e-4, weight_decay=0.)
    inputs = torch.randint(64, (1, length), device=device)
    targets = (inputs + 1) % 64
    document_ids = None
    if packed:
        document_ids = (torch.arange(length, device=device) >= length // 2).to(torch.int32)[None, :]
        targets[0, length // 2 - 1] = -1
    optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()
    loss = model(inputs, targets, document_ids=document_ids)
    torch.cuda.synchronize(device)
    forward = time.perf_counter() - start
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    torch.cuda.synchronize(device)
    backward = time.perf_counter() - start - forward
    optimizer.step()
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device)
    loss_value = float(loss.detach())
    optimizer.zero_grad(set_to_none=True)
    del targets, loss, optimizer
    isolation_error = packed_tail_error(model, inputs, document_ids) if packed else None
    del inputs, document_ids
    recall = recall_probe(model, length, device)
    held_out = recall_probe(model, length, device, seed=917)
    return {
        "length": length, "gpu": torch.cuda.get_device_name(device), "packed": packed,
        "gdn_backend": model.transformer.h[0].attn.last_gdn_backend,
        "train_loss": loss_value, "forward_s": forward, "backward_s": backward,
        "update_s": seconds, "supervised_tokens_s": (length - int(packed)) / seconds,
        "train_peak_bytes": peak, "recall": recall, "held_out_recall": held_out,
        "recall_interpretation": "Untrained model; random successor training does not teach keyed retrieval",
        "background_kind": "synthetic_random_tokens",
        "packed_tail_max_abs_error": isolation_error,
        "recall_hits": sum(case["expected"] == case["predicted"] for case in recall),
        "held_out_recall_hits": sum(case["expected"] == case["predicted"] for case in held_out),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", nargs="+", type=int)
    parser.add_argument("--packed", action="store_true", help="Synthetic benchmark with two isolated documents")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint-dir", type=Path, help="Directory with published checkpoint metadata and payloads")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--checkpoint-id", help="Require this additional checkpoint identity")
    parser.add_argument("--model-config", type=Path, help="Require this model config to match checkpoint metadata")
    parser.add_argument("--tokenizer", type=Path, help="Require this tokenizer snapshot or directory to match")
    parser.add_argument("--background-parquet", type=Path, help="Fixed probe document")
    parser.add_argument("--held-out-parquet", type=Path, help="Independent probe document")
    parser.add_argument("--test-background-parquet", type=Path, help="Distinct document for the extra independent test cases")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--compute-dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--fixed-seed", type=int, default=43)
    parser.add_argument("--held-out-seed", type=int, default=917)
    parser.add_argument("--sample-seed", type=int, default=1409)
    parser.add_argument("--depths", type=float, nargs="+", default=[0.0625, 0.5, 0.9375])
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--distractors", type=int, default=2)
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--memorize-work", type=Path, help="Train on the three fixed probes in a new directory")
    parser.add_argument("--memorize-steps", type=int, default=64)
    parser.add_argument("--memorize-lr", type=float, default=0.01)
    args = parser.parse_args(argv)
    if any(length < 64 for length in args.lengths) or sorted(set(args.lengths)) != args.lengths:
        parser.error("Context lengths must be unique, ascending and at least 64")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    if args.checkpoint_dir is not None:
        if args.checkpoint_step is None or args.checkpoint_step < 0:
            parser.error("Keyed retrieval requires an explicit nonnegative --checkpoint-step")
        if args.background_parquet is None or args.held_out_parquet is None:
            parser.error("Keyed retrieval requires --background-parquet and --held-out-parquet")
        if args.lengths[0] != 128:
            parser.error("Keyed retrieval must start at the 128-token gate")
        if (len(args.depths) != 3 or len(set(args.depths)) != 3 or
                not all(0.0 <= value <= 1.0 for value in args.depths)):
            parser.error("Provide three distinct depths within [0, 1]")
        if (args.samples < 30 or args.distractors < 0 or not 0 < args.min_accuracy <= 1
                or len({args.fixed_seed, args.held_out_seed, args.sample_seed}) != 3):
            parser.error("Require at least 30 samples, distinct seeds, nonnegative distractors and a valid threshold")
        if args.memorize_work is not None and (args.memorize_steps <= 0 or not 0 < args.memorize_lr < math.inf):
            parser.error("Memorization requires positive updates and a finite positive learning rate")
        results = real_recall_probe(args)
    else:
        if (args.checkpoint_step is not None or args.background_parquet is not None
                or args.held_out_parquet is not None or args.test_background_parquet is not None
                or args.memorize_work is not None or args.device != "cuda"):
            parser.error("Synthetic benchmark uses CUDA. Retrieval requires --checkpoint-dir.")
        results = (benchmark(length, torch.device("cuda"), packed=args.packed) for length in args.lengths)
    for result in results:
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
