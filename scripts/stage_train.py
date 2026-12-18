"""Shared local training loop for CPT, response/logits distillation and DPO."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random

import torch
from nanochat.training_routes.parallel import StageGroup
from nanochat.training_routes.stage_optimizer import make_optimizer
from nanochat.training_routes.context_extension import extension_config, apply_extension, check_extension_data
from nanochat.training_routes.fim import FillMiddle, MARKERS
from nanochat.training_routes.overlap import ValidationOverlap
from nanochat.training_routes.exposure import Exposure
from nanochat.training_routes.admission import SplitGuard, distill_messages, rlvr_messages, questions
from nanochat.training_routes.disk_examples import DiskExamples
from nanochat.training_routes.teachers import load_mixture

from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint, save_checkpoint, tokenizer_sha256
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.cooperative_stop import StopSignals
from nanochat.model_config import bind_model_config
from nanochat.training_routes.stage_options import parse_routes, stage_settings
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.sampling import prepare_datasets, draw
from nanochat.training_routes.decay import decay_fraction
from nanochat.training_routes.recompute import configure_memory


def load_examples(path, encode, *, storage=None):
    digest = hashlib.sha256()
    teachers = {}
    examples = [] if storage is None else DiskExamples(storage)
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    examples.extend(encode(row))
                    teacher = row.get("teacher")
                    if isinstance(teacher, str) and teacher.strip():
                        teachers[teacher] = teachers.get(teacher, 0) + 1
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    if not examples:
        raise ValueError(f"{path}: no usable training examples")
    identity = {"path": str(path.resolve()), "sha256": digest.hexdigest()}
    if teachers:
        identity["teacher_counts"] = teachers
    return examples, identity


def encode_row(row, mode, tokenizer, limit, *, overlap=None, validation=False):
    if mode == "cpt":
        content = row["text"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("text must be a nonempty string")
        bos = tokenizer.get_bos_token_id()
        tokens = tokenizer.encode(content)
        if overlap is not None:
            overlap.check(tokens, validation)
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
        conversations = [{"messages": rlvr_messages(row) if mode == "rlvr" else distill_messages(row)}]

    example = []
    for conversation in conversations:
        ids, mask = tokenizer.render_conversation(conversation)
        if len(ids) - 1 > limit:
            raise ValueError(f"conversation exceeds {limit} input tokens")
        if mode in ("dpo", "rlvr"):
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
    if mode in ("distill", "cpt"):
        parser.add_argument("--teacher-dir", type=Path)
        parser.add_argument("--teacher-step", type=int)
        parser.add_argument("--temperature", type=float, default=2.0)
        parser.add_argument("--soft-weight", type=float, default=0.5)
    if mode == "dpo":
        parser.add_argument("--beta", type=float, default=0.1)
    if mode == "rlvr":
        parser.add_argument("--group-size", type=int, default=4)
        parser.add_argument("--reply-budget", type=int, default=128)
        parser.add_argument("--verifier", choices=("exact", "numeric_last"), default="exact")
        parser.add_argument("--advantage", choices=("center", "grpo", "rloo"), default="grpo")
        parser.add_argument("--online-reward", type=Path)
    from scripts.optimization_profile import add_stage_budget
    add_stage_budget(parser)
    args = parse_routes(parser, mode)
    if mode == "rlvr" and (args.group_size < 2 or args.reply_budget < 2 or
                           args.parallel != "single" or args.sampler == "hard"):
        parser.error("RLVR needs a single device, group and budget >= 2, uniform or length sampling")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 and args.parallel == "single":
        parser.error("This entry point requires a single process unless --parallel data is used")
    if args.steps < 1 or args.source_step < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("steps and lr must be positive and source-step must be nonnegative")
    if args.save_every < 0 or args.accumulation_steps < 1:
        parser.error("save-every must be nonnegative and accumulation-steps must be positive")
    if args.resume_step is not None and not 1 <= args.resume_step < args.steps:
        parser.error("resume-step must be a committed update before the final step")
    if mode in ("distill", "cpt") and (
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
        mode in ("distill", "cpt") and args.teacher_dir and args.teacher_dir.resolve() == args.output_dir.resolve()
    ):
        parser.error("output-dir must differ from checkpoint inputs")
    if (args.output_dir / f"meta_{args.steps:06d}.json").exists():
        parser.error("output checkpoint already exists")

    group = StageGroup(args)
    try:
        with ExitStack() as resources:
            return train_stage(mode, parser, args, group, resources)
    finally:
        group.close()


def train_stage(mode, parser, args, group, resources):
    from scripts.optimization_profile import stage_budget
    budget_guard = stage_budget(args, group.size)
    load_split = partial(load_examples, storage=resources if args.example_storage == "disk" else None)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + group.rank)
    device = group.device
    precision = resolve_precision_policy(device, args.compute_dtype)
    model, tokenizer, source = build_model(
        args.source_dir, args.source_step, device, "train",
        precision_policy=precision, allow_precision_change=True,
    )
    extend = mode == "cpt" and args.extend_context_to is not None
    original_length = model.config.sequence_len
    if extend:
        extended = extension_config(model.config, args.extend_context_to, args.extension_rope)
        if args.resume_step is None:
            apply_extension(model, extended)
    resume_meta = None
    if args.resume_step is not None:
        # Release source weights before allocating the resumed policy.
        del model
        model, resumed_tokenizer, resume_meta = build_model(
            args.output_dir, args.resume_step, device, "train", precision_policy=precision,
        )
        if tokenizer_sha256(resumed_tokenizer) != tokenizer_sha256(tokenizer):
            raise ValueError("Resume checkpoint tokenizer differs from source")
    if extend and model.config != extended:
        raise ValueError("Resume checkpoint has a different context extension")
    reference, reference_meta = None, None
    extra_records = []
    capacity = model.config.sequence_len
    configure_memory(model, args)
    if mode in ("distill", "cpt") and args.kd_loss == "topk" and not 1 <= args.teacher_top_k <= model.config.vocab_size:
        parser.error("teacher-top-k outside vocabulary")
    reward_path = getattr(args, "online_reward", None)
    if (mode == "dpo" and args.preference != "simpo") or reward_path or getattr(args, "teacher_dir", None):
        directory, step = ((args.source_dir, args.source_step) if mode in ("dpo", "rlvr")
                           else (args.teacher_dir, args.teacher_step))
        reference, reference_tokenizer, reference_meta = build_model(
            directory, step, device, "eval", precision_policy=precision,
        )
        if tokenizer_sha256(reference_tokenizer) != tokenizer_sha256(tokenizer):
            raise ValueError("Teacher/reference and policy tokenizer fingerprints differ")
        reference.requires_grad_(False)
        if reference.config.vocab_size != model.config.vocab_size:
            raise ValueError("Reference model vocabulary size differs")
        if getattr(args, "extra_teacher", None):
            reference, extra_records = load_mixture(args, reference, tokenizer, device, precision)
            capacity = min(capacity, reference.capacity)
        else:
            capacity = min(capacity, reference.config.sequence_len)
    apply_precision_policy(precision)
    limit = capacity if args.max_seq_len is None else args.max_seq_len
    if extend and limit != args.extend_context_to:
        parser.error("Teacher context is shorter than the requested CPT extension")
    fim = FillMiddle(tokenizer, limit, args.fim_rate) if mode == "cpt" and args.fim_rate else None
    if not 1 <= limit <= capacity:
        parser.error(f"max-seq-len must be between 1 and {capacity}")

    overlap = (ValidationOverlap(args.reject_overlap_tokens)
               if mode == "cpt" and args.reject_overlap_tokens else None)

    student_fraction = getattr(args, "on_policy_fraction", 0.)
    guard = SplitGuard(mode) if args.data_guard != "off" or reward_path or student_fraction or mode == "rlvr" else None

    online = mode == "dpo" and reward_path
    scorer = None
    if mode == "rlvr":
        from scripts.rlvr_train import rollout, backward_group, learned_score
    if online or student_fraction:
        from scripts.online_pair import sample_reply
    if reward_path:
        from scripts.reward_train import load_head

        kinds = ("outcome", "process") if mode == "rlvr" else ("pair", "outcome")
        head, head_hash, ranking_weight = load_head(reward_path, source["checkpoint_id"], device, kinds)
        if mode == "rlvr":
            scorer = partial(learned_score, tokenizer, reference, head=head, weight=ranking_weight)
        reward_prompts = set(head["prompts"])

    def encode(row):
        if mode == "rlvr":
            check_gold(row)
        if guard:
            guard.check(row, False)
        if online:
            if not isinstance(row["prompt"], str) or not row["prompt"].strip():
                raise ValueError("Expected a plain-text online prompt")
            prefix = tokenizer.render_for_completion({"messages": [
                {"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": ""}]},
                max_tokens=limit-2)
            return [((prefix, []),)]
        return encode_row(row, mode, tokenizer, limit, overlap=overlap)

    def check_gold(row):
        from decimal import Decimal, InvalidOperation
        gold = rlvr_messages(row)[-1]["content"]
        if args.verifier == "numeric_last":
            try:
                if not Decimal(gold).is_finite():
                    raise ValueError("Expected finite numeric gold")
            except InvalidOperation as exc:
                raise ValueError("Invalid numeric gold") from exc

    def encode_validation(row):
        if mode == "rlvr":
            check_gold(row)
        if reward_path:
            prompts = rlvr_messages(row) if mode == "rlvr" else row["prompt"]
            if any(key.hex() in reward_prompts for key in questions(prompts)):
                raise ValueError("Online validation requires prompts unseen by the reward model")
        if guard:
            guard.check(row, True)
        return encode_row(row, mode, tokenizer, limit, overlap=overlap, validation=True)

    val, val_identity = load_split(args.validation, encode_validation)
    replay, replay_val = None, None
    if mode == "cpt" and args.replay_validation:
        replay_val, replay_identity = load_split(args.replay_validation, encode_validation)
    if overlap and not overlap.held_out:
        parser.error("Overlap width exceeds all validation documents")
    train, train_identity = load_split(args.train, encode)
    inputs = {"train": train_identity, "validation": val_identity}
    datasets = {"train": train}
    for name, path in args.task:
        datasets[name], inputs[name] = load_split(Path(path), encode)
    if mode == "cpt":
        if args.replay:
            replay, inputs["replay"] = load_split(args.replay, encode)
            datasets["replay"] = replay
        if args.replay_validation:
            inputs["replay_validation"] = replay_identity
    schedule = {}
    if args.sampling_schedule:
        schedule, inputs["schedule"] = sampling_schedule(args.sampling_schedule, datasets.keys(), args.steps)
        active = {name for names, weights in schedule.values() for name, weight in zip(names, weights) if weight > 0}
        if set(datasets) - active:
            parser.error(f"Sampling schedule never selects: {sorted(set(datasets) - active)}")
    training_hashes = {inputs[name]["sha256"] for name in datasets}
    if any(inputs[name]["sha256"] in training_hashes for name in ("validation", "replay_validation") if name in inputs):
        raise ValueError("A validation file is identical to a training file")

    prepare_datasets(datasets, (val, replay_val), args)
    if extend:
        check_extension_data(datasets, val, original_length, limit)
    if fim and not any(len(e[0][1]) >= 3 for dataset in datasets.values() for e in dataset):
        parser.error("FIM requires samples with at least three tokens")

    objective = make_objective(mode, model, None if mode == "rlvr" else reference, args, device)
    validation_objective = (make_objective(mode, model, None, args, device)
                            if mode == "cpt" and reference is not None else objective)

    @torch.no_grad()
    def evaluate(examples):
        model.eval()
        total_loss, correct, count = 0.0, 0.0, 0
        for example in examples:
            if mode == "rlvr":
                correct += rollout(model, tokenizer, example, None, limit, args, evaluate=True)
            loss, margin = validation_objective(example)
            weight = example_weight(example)
            total_loss += loss.double() * weight
            count += weight
            if margin is not None:
                correct += (margin.sign() + 1) * 0.5
        metrics = {"loss": float(total_loss) / count}
        if mode == "rlvr":
            metrics["verified_accuracy"] = correct / len(examples)
        if mode == "dpo":
            metrics["preference_accuracy"] = float(correct) / count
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

    settings = stage_settings(args)
    if reward_path:
        settings["reward_sha256"] = head_hash
    if extra_records:
        settings["extra_teachers"] = [dict(checkpoint_identity(meta), weight=weight)
                                      for meta, weight in extra_records]
    if fim:
        settings["fim_markers"] = list(MARKERS)
    binding = {
        "objective": getattr(args, "preference", mode) if mode != "distill" else ("logits_kd" if reference else "response_ce"),
        "source": checkpoint_identity(source),
        "reference": checkpoint_identity(reference_meta) if reference_meta else None,
        "inputs": inputs,
        "settings": settings,
        "optimizer": "AdamW" if args.optimizer == "adamw" else "CPUAdamW",
    }
    if mode != "cpt":
        from scripts.chat_rl_state import stage_provenance
        binding["chat_binding"] = chat_resume_binding(tokenizer_sha256(tokenizer))
        provenance = stage_provenance(source, binding)
    contract = {
        "version": 1,
        "training": binding,
        "precision": precision.as_dict(),
        "torch_version": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cpu_threads": torch.get_num_threads(),
    }
    if group.size > 1:
        contract["world_size"] = group.size
        group.check_contract({**contract, "budget_enabled": budget_guard is not None})
    optimizer = make_optimizer(model, args)
    completed = args.resume_step or 0
    exposure = Exposure(limit) if mode == "cpt" else None
    if resume_meta is not None:
        resume = resume_meta.get("stage_resume", {})
        if resume.get("contract") != contract or resume.get("completed") != completed:
            raise ValueError("Resume contract differs from the requested checkpoint, data or training settings")
        state = load_optimizer_checkpoint(args.output_dir, completed, torch.device("cpu"), rank=group.rank)
        rng_state = state.pop("stage_rng")
        if exposure is not None:
            exposure = Exposure(limit, state.pop("cpt_exposure", None))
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
        example = draw(dataset, rng, args, update, objective)
        if online:
            return sample_reply(model, tokenizer, list(example[0][0]), limit, rng, reference, ranking_weight)
        if student_fraction and rng.random() < student_fraction:
            ids, _ = example[0]
            marker = tokenizer.encode_special("<|assistant_start|>")
            start = max(i for i, token in enumerate(ids) if token == marker)
            return sample_reply(model, tokenizer, list(ids[:start+1]), limit, rng)
        return fim.transform(example, rng) if fim else example

    def publish(update, metrics):
        metadata = {
            **bind_model_config(model.config),
            "precision_policy": precision.as_dict(),
            "step": update,
            "stage_training": {**binding, "before": before, "after": metrics},
            "stage_resume": {"contract": contract, "completed": update,
                             "rank_states": [{"rank": i} for i in range(group.size)]},
        }
        if mode != "cpt":
            metadata["chat_protocol"] = chat_protocol_record()
            if provenance:
                metadata["stage_training"]["rl_provenance"] = provenance
        state = optimizer.state_dict()
        if exposure is not None:
            summary = exposure.summary(group)
            if update == args.steps and extend and not summary["full_length_sequences"]:
                raise ValueError("No full-length sequence trained during context extension")
            metadata["stage_training"]["exposure"] = summary
            state["cpt_exposure"] = exposure.counts.copy()
        state["stage_rng"] = {
            "sampler": rng.getstate(), "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        save_checkpoint(args.output_dir, update, model.state_dict(), state, metadata,
                        rank=group.rank, tokenizer=tokenizer)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with group.lock(args.output_dir):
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
                if budget_guard and group.total(not budget_guard.can_start_step(args.budget_expected_step_seconds)):
                    if step > completed and not (args.save_every and step % args.save_every == 0):
                        publish(step, None)
                    print(json.dumps({"budget_stopped_at": step}), flush=True)
                    raise SystemExit(130)
                factor = min(update / warmup, 1 - 0.9 * max(update - warmup, 0) / max(args.steps - warmup, 1))
                if update > warmup and args.lr_decay != "linear":
                    factor = 0.1 + 0.9 * decay_fraction(args.lr_decay, (args.steps - update) / (args.steps - warmup))
                optimizer.param_groups[0]["lr"] = args.lr * factor
                optimizer.zero_grad(set_to_none=True)
                examples = [sample(update) for _ in range(args.accumulation_steps)]
                if mode == "rlvr":
                    active = hits = 0
                    for example in examples:
                        batch, correct = rollout(model, tokenizer, example, rng, limit, args, scorer)
                        hits += correct
                        if any(adv for _, adv in batch):
                            active += 1
                            backward_group(model, batch, device, 1 / len(examples))
                    if not active:
                        raise ValueError("No reward variation, refusing a zero-signal RLVR update")
                    print(json.dumps(dict(update=update, active_groups=active,
                                          verified_fraction=hits / (len(examples) * args.group_size))))
                else:
                    weights = [example_weight(example) for example in examples]
                    total_weight = group.total(sum(weights))
                    for example, weight in zip(examples, weights):
                        loss, _ = objective(example)
                        if not torch.isfinite(loss):
                            raise ValueError(f"Nonfinite training loss on update {update}")
                        (loss * (weight / total_weight)).backward()
                group.sync_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if exposure is not None:
                    exposure.record(examples)
                stopping = group.total(signals.requested)
                if update == args.steps:
                    after = validation_metrics()
                    publish(update, after)
                    print(json.dumps({"after": after}), flush=True)
                elif stopping or (args.save_every and update % args.save_every == 0):
                    publish(update, None)
                if stopping and update < args.steps:
                    print(json.dumps({"interrupted_at": update}), flush=True)
                    raise SystemExit(130)
        finally:
            signals.restore()
