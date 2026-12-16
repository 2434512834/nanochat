"""Shared local training loop for CPT, response/logits distillation and DPO."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

import torch
from filelock import FileLock

from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint, save_checkpoint, tokenizer_sha256
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.cooperative_stop import StopSignals
from nanochat.model_config import bind_model_config
from nanochat.stage_objectives import completion_logps, distillation_loss, dpo_loss


def load_examples(path, encode):
    digest = hashlib.sha256()
    examples = []
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    examples.extend(encode(row))
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    if not examples:
        raise ValueError(f"{path}: no usable training examples")
    return examples, {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def encode_row(row, mode, tokenizer, limit):
    if mode == "cpt":
        content = row["text"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("text must be a nonempty string")
        bos = tokenizer.get_bos_token_id()
        tokens = tokenizer.encode(content)
        if not tokens:
            raise ValueError("text produced no tokens")
        for start in range(0, len(tokens), limit):
            chunk = tokens[start:start + limit]
            previous = bos if start == 0 else tokens[start - 1]
            yield (([previous] + chunk[:-1], chunk),)
        return

    if mode == "dpo":
        prompt = row["prompt"]
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        if not isinstance(prompt, list) or not prompt or not isinstance(prompt[-1], dict) or prompt[-1].get("role") != "user":
            raise ValueError("prompt must be user text or messages ending with a user turn")
        chosen, rejected = row["chosen"], row["rejected"]
        if any(not isinstance(reply, str) or not reply.strip() for reply in (chosen, rejected)) or chosen == rejected:
            raise ValueError("chosen and rejected must be distinct nonempty strings")
        conversations = [{"messages": prompt + [{"role": "assistant", "content": reply}]}
                         for reply in (chosen, rejected)]
    else:
        conversations = [{"messages": row["messages"]}]

    example = []
    for conversation in conversations:
        ids, mask = tokenizer.render_conversation(conversation)
        if len(ids) - 1 > limit:
            raise ValueError(f"conversation exceeds {limit} input tokens")
        if mode == "dpo":
            # Score the final reply only, even when the prompt includes assistant history.
            begin = len(tokenizer.render_for_completion(conversation))
            mask = [0] * begin + mask[begin:]
        targets = [token if active else -100 for token, active in zip(ids[1:], mask[1:])]
        if not any(token != -100 for token in targets):
            raise ValueError("conversation has no supervised tokens")
        example.append((ids[:-1], targets))
    if mode == "dpo" and example[0] == example[1]:
        raise ValueError("chosen and rejected tokenize identically")
    yield tuple(example)


def sampling_schedule(path, names, steps):
    raw = path.read_bytes()
    phases = json.loads(raw)
    if not isinstance(phases, list) or not phases:
        raise ValueError("Sampling schedule must contain at least one phase")
    result = {}
    previous = 0
    for phase in phases:
        start, weights = phase["start_step"], phase["weights"]
        if type(start) is not int or not previous < start <= steps or (not result and start != 1):
            raise ValueError("Sampling phases must start at step 1 and increase within the training run")
        if not isinstance(weights, dict) or not weights or weights.keys() - names:
            raise ValueError("Each sampling phase needs weights for known task names")
        values = tuple(weights.values())
        if any(type(w) not in (float, int) or not math.isfinite(w) or w < 0 for w in values) or not 0 < sum(values) < math.inf:
            raise ValueError("Task weights must be finite and nonnegative with a positive finite sum")
        result[start] = (tuple(weights), values)
        previous = start
    return result, {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}


def main(mode):
    parser = argparse.ArgumentParser(description=f"Run nanochat {mode} from a verified checkpoint", allow_abbrev=False)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--save-every", type=int, default=0, help="publish at this update interval")
    parser.add_argument("--resume-step", type=int, help="resume a committed update in output-dir")
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--pipeline-id", help=argparse.SUPPRESS)
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", nargs=2, action="append", default=[], metavar=("NAME", "JSONL"))
    parser.add_argument("--sampling-schedule", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    if mode == "cpt":
        parser.add_argument("--replay", type=Path)
        parser.add_argument("--replay-validation", type=Path)
        parser.add_argument("--replay-fraction", type=float, default=0.2)
    if mode == "distill":
        parser.add_argument("--teacher-dir", type=Path)
        parser.add_argument("--teacher-step", type=int)
        parser.add_argument("--temperature", type=float, default=2.0)
        parser.add_argument("--soft-weight", type=float, default=0.5)
    if mode == "dpo":
        parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This entry point requires a single process")
    if args.steps < 1 or args.source_step < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("steps and lr must be positive and source-step must be nonnegative")
    if args.save_every < 0 or args.accumulation_steps < 1:
        parser.error("save-every must be nonnegative and accumulation-steps must be positive")
    if args.resume_step is not None and not 1 <= args.resume_step < args.steps:
        parser.error("resume-step must be a committed update before the final step")
    if mode == "distill" and (
        (args.teacher_dir is None) != (args.teacher_step is None)
        or (args.teacher_step is not None and args.teacher_step < 0)
        or not math.isfinite(args.temperature) or args.temperature <= 0
        or not 0 < args.soft_weight <= 1
    ):
        parser.error("invalid teacher checkpoint, temperature or soft weight")
    if mode == "dpo" and (not math.isfinite(args.beta) or args.beta <= 0):
        parser.error("beta must be finite and positive")
    if mode == "cpt" and not 0 <= args.replay_fraction < 1:
        parser.error("replay-fraction must be in [0, 1)")
    names = [name for name, _ in args.task]
    if len(set(names)) != len(names) or set(names) & {"train", "validation", "replay", "replay_validation", "schedule"}:
        parser.error("task names must be unique and must not use reserved split names")
    if args.task and not args.sampling_schedule:
        parser.error("additional tasks require --sampling-schedule")
    if args.source_dir.resolve() == args.output_dir.resolve() or (
        mode == "distill" and args.teacher_dir and args.teacher_dir.resolve() == args.output_dir.resolve()
    ):
        parser.error("output-dir must differ from checkpoint inputs")
    if (args.output_dir / f"meta_{args.steps:06d}.json").exists():
        parser.error("output checkpoint already exists")

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    precision = resolve_precision_policy(device, "float32")
    model, tokenizer, source = build_model(
        args.source_dir, args.source_step, device, "train",
        precision_policy=precision, allow_precision_change=True,
    )
    resume_meta = None
    if args.resume_step is not None:
        # Release source weights before allocating the resumed policy.
        del model
        model, resumed_tokenizer, resume_meta = build_model(
            args.output_dir, args.resume_step, device, "train", precision_policy=precision,
        )
        if tokenizer_sha256(resumed_tokenizer) != tokenizer_sha256(tokenizer):
            raise ValueError("Resume checkpoint tokenizer differs from source")
    reference, reference_meta = None, None
    if mode == "dpo" or (mode == "distill" and args.teacher_dir):
        directory, step = ((args.source_dir, args.source_step) if mode == "dpo"
                           else (args.teacher_dir, args.teacher_step))
        reference, reference_tokenizer, reference_meta = build_model(
            directory, step, device, "eval", precision_policy=precision,
        )
        if tokenizer_sha256(reference_tokenizer) != tokenizer_sha256(tokenizer):
            raise ValueError("Teacher/reference and policy tokenizer fingerprints differ")
        reference.requires_grad_(False)
    apply_precision_policy(precision)
    capacity = min(model.config.sequence_len, reference.config.sequence_len) if reference else model.config.sequence_len
    limit = capacity if args.max_seq_len is None else args.max_seq_len
    if not 1 <= limit <= capacity:
        parser.error(f"max-seq-len must be between 1 and {capacity}")

    def encode(row):
        return encode_row(row, mode, tokenizer, limit)

    train, train_identity = load_examples(args.train, encode)
    val, val_identity = load_examples(args.validation, encode)
    inputs = {"train": train_identity, "validation": val_identity}
    datasets = {"train": train}
    for name, path in args.task:
        datasets[name], inputs[name] = load_examples(Path(path), encode)
    replay, replay_val = None, None
    if mode == "cpt":
        if args.replay:
            replay, inputs["replay"] = load_examples(args.replay, encode)
            datasets["replay"] = replay
        if args.replay_validation:
            replay_val, inputs["replay_validation"] = load_examples(args.replay_validation, encode)
    schedule = {}
    if args.sampling_schedule:
        schedule, inputs["schedule"] = sampling_schedule(args.sampling_schedule, datasets.keys(), args.steps)
    training_hashes = {inputs[name]["sha256"] for name in datasets}
    if any(inputs[name]["sha256"] in training_hashes for name in ("validation", "replay_validation") if name in inputs):
        raise ValueError("A validation file is identical to a training file")

    def objective(example):
        if mode == "dpo":
            scores, baseline = [], []
            for ids, targets in example:
                x = torch.tensor([ids], device=device)
                y = torch.tensor([targets], device=device)
                with torch.no_grad():
                    baseline.append(completion_logps(reference(x), y).squeeze(0))
                scores.append(completion_logps(model(x), y).squeeze(0))
            loss, margin = dpo_loss(torch.stack(scores), torch.stack(baseline), args.beta)
            return loss, float(margin > 0) + 0.5 * float(margin == 0)

        ids, targets = example[0]
        x = torch.tensor([ids], device=device)
        y = torch.tensor([targets], device=device)
        if reference is not None:
            with torch.no_grad():
                teacher_logits = reference(x)
            return distillation_loss(model(x), teacher_logits, y, args.temperature, args.soft_weight), None
        # GPT's native supervised loss uses -1 for ignored targets.
        return model(x, y.masked_fill(y == -100, -1)), None

    @torch.no_grad()
    def evaluate(examples):
        model.eval()
        total_loss, correct, count = 0.0, 0.0, 0
        for example in examples:
            loss, accuracy = objective(example)
            weight = example_weight(example)
            total_loss += loss.item() * weight
            count += weight
            if accuracy is not None:
                correct += accuracy
        metrics = {"loss": total_loss / count}
        if mode == "dpo":
            metrics["preference_accuracy"] = correct / count
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("Nonfinite validation metric")
        return metrics

    def validation_metrics():
        metrics = {"validation": evaluate(val)}
        if replay_val is not None:
            metrics["replay_validation"] = evaluate(replay_val)
        return metrics

    def example_weight(example):
        return 1 if mode == "dpo" else sum(token != -100 for token in example[0][1])

    def checkpoint_identity(meta):
        directory = Path(meta["checkpoint_dir"])
        step = meta["step"]
        identity = {key: meta.get(key) for key in ("checkpoint_dir", "step", "checkpoint_id")}
        if not identity["checkpoint_id"]:
            with (directory / f"model_{step:06d}.pt").open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            identity["model_sha256"] = digest.hexdigest()
        return identity

    settings = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key not in ("save_every", "resume_step")
    }
    binding = {
        "objective": mode if mode != "distill" else ("logits_kd" if reference else "response_ce"),
        "source": checkpoint_identity(source),
        "reference": checkpoint_identity(reference_meta) if reference_meta else None,
        "inputs": inputs,
        "settings": settings,
        "optimizer": "AdamW",
    }
    if mode != "cpt":
        binding["chat_binding"] = chat_resume_binding(tokenizer_sha256(tokenizer))
    contract = {
        "version": 1,
        "training": binding,
        "precision": precision.as_dict(),
        "torch_version": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cpu_threads": torch.get_num_threads(),
    }
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    completed = args.resume_step or 0
    if resume_meta is not None:
        resume = resume_meta.get("stage_resume", {})
        if resume.get("contract") != contract or resume.get("completed") != completed:
            raise ValueError("Resume contract differs from the requested checkpoint, data or training settings")
        state = load_optimizer_checkpoint(args.output_dir, completed, torch.device("cpu"))
        rng_state = state.pop("stage_rng")
        optimizer.load_state_dict(state)
        rng.setstate(rng_state["sampler"])
        torch.set_rng_state(rng_state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng_state["cuda"], device=device)
        before = resume_meta["stage_training"]["before"]
    else:
        before = validation_metrics()
        print(json.dumps({"before": before}), flush=True)

    def sample(update):
        if schedule:
            active_tasks, weights = schedule[max(start for start in schedule if start <= update)]
            dataset = datasets[rng.choices(active_tasks, weights=weights, k=1)[0]]
        else:
            dataset = replay if replay is not None and rng.random() < args.replay_fraction else train
        return rng.choice(dataset)

    def publish(update, metrics):
        metadata = {
            **bind_model_config(model.config),
            "precision_policy": precision.as_dict(),
            "step": update,
            "stage_training": {**binding, "before": before, "after": metrics},
            "stage_resume": {"contract": contract, "completed": update, "rank_states": [{"rank": 0}]},
        }
        if mode != "cpt":
            metadata["chat_protocol"] = chat_protocol_record()
        state = optimizer.state_dict()
        state["stage_rng"] = {
            "sampler": rng.getstate(), "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        save_checkpoint(args.output_dir, update, model.state_dict(), state, metadata, tokenizer=tokenizer)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / ".stage-training.lock"), timeout=0):
        steps = [int(path.stem[5:]) for path in args.output_dir.glob("meta_*.json")
                 if path.stem[5:].isdigit()]
        if max(steps, default=0) != completed or (not completed and steps):
            raise ValueError("Resume the latest published update or choose a new output directory")
        signals = StopSignals()
        signals.install()
        try:
            model.train()
            warmup = max(1, math.ceil(args.steps * 0.05))
            for update in range(completed + 1, args.steps + 1):
                step = update - 1
                factor = min(update / warmup, 1 - 0.9 * max(update - warmup, 0) / max(args.steps - warmup, 1))
                optimizer.param_groups[0]["lr"] = args.lr * factor
                optimizer.zero_grad(set_to_none=True)
                examples = [sample(update) for _ in range(args.accumulation_steps)]
                weights = [example_weight(example) for example in examples]
                total_weight = sum(weights)
                for example, weight in zip(examples, weights):
                    loss, _ = objective(example)
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite training loss on update {update}")
                    (loss * (weight / total_weight)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if update == args.steps:
                    after = validation_metrics()
                    publish(update, after)
                    print(json.dumps({"after": after}), flush=True)
                elif signals.requested or (args.save_every and update % args.save_every == 0):
                    publish(update, None)
                if signals.requested and update < args.steps:
                    print(json.dumps({"interrupted_at": update}), flush=True)
                    raise SystemExit(130)
        finally:
            signals.restore()
