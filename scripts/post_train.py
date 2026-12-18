"""Single-device continued pretraining, offline sequence KD and sigmoid DPO."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from nanochat.common import resolve_precision_policy
from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint, save_checkpoint


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_rows(path, hashes):
    raw = Path(path).read_bytes()
    hashes[path] = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected nonempty JSONL objects")
    return rows


def field(row, name):
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty string for {name}")
    return value


def encode(row, kind, tok, limit):
    if kind == "cpt":
        text = field(row, "text")
        ids = tok.encode(text, prepend=tok.get_bos_token_id())
        if len(ids) > limit + 1:
            raise ValueError("Split long documents before training")
        return [(ids[:-1], ids[1:])]

    prompt = field(row, "prompt")
    if kind == "kd":
        field(row, "teacher")
        answers = [field(row, "response")]
    else:
        answers = [field(row, key) for key in ("chosen", "rejected")]
        if answers[0].strip() == answers[1].strip():
            raise ValueError("Identical preference responses")
    examples = []
    for answer in answers:
        ids, mask = tok.render_conversation({"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]})
        if len(ids) > limit + 1 or not any(mask[1:]):
            raise ValueError("Invalid or overlong response")
        examples.append((ids[:-1], [i if m else -1 for i, m in zip(ids[1:], mask[1:])]))
    if len(examples) == 2 and examples[0] == examples[1]:
        raise ValueError("Identical tokenized responses")
    return examples


def nll(model, example):
    x, y = (torch.tensor([v], device=model.get_device()) for v in example)
    return model(x, y, loss_reduction="sum")


def margin(model, pair):
    return nll(model, pair[1]) - nll(model, pair[0])


def objective(model, sample, beta):
    examples, reference = sample
    if reference is not None:
        return -F.logsigmoid(beta * (margin(model, examples) - reference))
    return nll(model, examples[0]) / sum(t != -1 for t in examples[0][1])


@torch.no_grad()
def evaluate(model, valid, general, beta, *, domain_bytes=None):
    was_training = model.training
    model.eval()
    try:
        total = math.fsum(nll(model, x).item() for x, _ in general)
        result = {"general_bpb": total / (math.log(2) * sum(size for _, size in general))}
        if valid[0][1] is not None:
            gaps = torch.stack([margin(model, pair) for pair, _ in valid])
            reference = gaps.new_tensor([ref for _, ref in valid])
            rewards = beta * (gaps - reference)
            result.update(
                chosen_win_rate=(gaps > 0).float().mean().item(),
                reward_accuracy=(rewards > 0).float().mean().item(),
                reward_margin=rewards.mean().item(),
                loss=-F.logsigmoid(rewards).mean().item(),
            )
        else:
            # Aggregate over supervised targets, including assistant_end for KD.
            total = math.fsum(nll(model, examples[0]).item() for examples, _ in valid)
            count = sum(t != -1 for examples, _ in valid for t in examples[0][1])
            result["loss"] = total / count
            if domain_bytes is not None:
                result["domain_bpb"] = total / (math.log(2) * domain_bytes)
        return result
    finally:
        model.train(was_training)


class ValidationRejected(ValueError):
    def __init__(self, baseline, after):
        super().__init__("Validation gate failed, checkpoint withheld")
        self.baseline = baseline
        self.after = after


def run(kind, argv=None, *, check_budget=lambda: None):
    parser = argparse.ArgumentParser(description=kind)
    for key in ("source", "output", "train", "valid", "general"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-bpb-increase", type=float, default=0.02)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", type=int)
    parser.set_defaults(beta=0.1, replay=None, replay_ratio=0.)
    if kind == "dpo":
        parser.add_argument("--beta", type=float, default=0.1)
    if kind == "cpt":
        parser.add_argument("--replay")
        parser.add_argument("--replay-ratio", type=float, default=0.)
    a = parser.parse_args(argv)
    if (a.source_step < 0 or a.steps < 1 or a.save_every < 0 or not 0 < a.lr < math.inf or
            not 0 < a.beta < math.inf or not 0 <= a.max_bpb_increase < math.inf or
            not 0 <= a.replay_ratio < 1 or bool(a.replay) != bool(a.replay_ratio) or
            (a.resume is not None and not 0 < a.resume < a.steps)):
        parser.error("Invalid training, replay or resume parameters")
    output = Path(a.output).resolve()
    if output == Path(a.source).resolve() or (output.exists() and any(output.iterdir())):
        parser.error("Use a new output directory")
    work = (output.parent.parent / "stage_work" / output.parent.name / output.name
            if output.parent.name in ("base_checkpoints", "chatsft_checkpoints")
            else output.parent / "stage_work" / output.name)
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    model, tok, meta = build_model(a.source, a.source_step, device, "train",
                                  precision_policy=resolve_precision_policy(device, "float32") if device.type == "cpu" else None,
                                  allow_precision_change=device.type == "cpu")
    hashes = {}
    seen = set()

    def load(path, stage):
        rows = read_rows(path, hashes)
        keys = {field(r, "text" if stage == "cpt" else "prompt").strip() for r in rows}
        if seen.intersection(keys):
            raise ValueError("Overlapping prompts or documents across splits")
        seen.update(keys)
        return rows

    @torch.no_grad()
    def prepare(rows):
        result = []
        for row in rows:
            check_budget()
            examples = encode(row, kind, tok, model.config.sequence_len)
            ref = margin(model, examples).item() if kind == "dpo" else None
            result.append((examples, ref))
        return result

    model.eval()
    train = prepare(load(a.train, kind))
    replay = prepare(load(a.replay, kind)) if a.replay else []
    held = load(a.valid, kind)
    valid = prepare(held)
    general = [(encode(r, "cpt", tok, model.config.sequence_len)[0], len(r["text"].encode()))
               for r in load(a.general, "cpt")]
    config = {k: v for k, v in vars(a).items() if k != "resume"}
    config.update(protocol_version=2, precision=meta["effective_precision_policy"],
                  attention_backend=model.attention_backend)
    provenance = dict(stage=kind, source_checkpoint_id=meta["checkpoint_id"], config=config, config_sha256=digest(config),
                      data_sha256=hashes, source_checkpoint={
                          "checkpoint_id": meta["checkpoint_id"], "step": a.source_step,
                          "manifest_sha256": digest(meta["checkpoint_manifest"])})
    domain_bytes = sum(len(r["text"].encode()) for r in held) if kind == "cpt" else None

    def metrics():
        return evaluate(model, valid, general, a.beta, domain_bytes=domain_bytes)

    if a.resume:
        del model
        model, tok, saved = build_model(work, a.resume, device, "train")
        if saved["provenance"] != provenance or model.attention_backend != config["attention_backend"]:
            raise ValueError("Resume provenance mismatch")
        baseline = saved["baseline"]
    else:
        baseline = metrics()
    model.train()
    if not all(map(math.isfinite, baseline.values())):
        raise FloatingPointError("Nonfinite validation baseline")
    # Keep small AdamW updates in FP32 without changing rotary buffers or activation dtype.
    for param in model.parameters():
        if param.dtype in (torch.bfloat16, torch.float16):
            param.data = param.detach().float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, foreach=False)
    if a.resume:
        optimizer.load_state_dict(load_optimizer_checkpoint(work, a.resume, device))
    metadata = dict(model_config=asdict(model.config), provenance=provenance, baseline=baseline,
                    precision_policy=meta["effective_precision_policy"])
    for step in range((a.resume or 0) + 1, a.steps + 1):
        check_budget()
        rng = random.Random(a.seed + step)
        pool = replay if rng.random() < a.replay_ratio else train
        optimizer.param_groups[0]["lr"] = a.lr * (1 + math.cos(math.pi * (step-1)/a.steps)) / 2
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, rng.choice(pool), a.beta)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        metadata["train_loss"] = loss.item()
        print(step, loss.item())
        if a.save_every and step % a.save_every == 0 and step < a.steps:
            save_checkpoint(work, step, model.state_dict(), optimizer.state_dict(), metadata, tokenizer=tok)
    after = metrics()
    print(json.dumps({"baseline": baseline, "after": after}))
    metric = "domain_bpb" if kind == "cpt" else "loss"
    if (not all(map(math.isfinite, [*baseline.values(), *after.values()])) or
            after["general_bpb"] > baseline["general_bpb"] + a.max_bpb_increase or
            after[metric] >= baseline[metric]):
        raise ValidationRejected(baseline, after)
    check_budget()
    metadata["after"] = after
    # Fresh chat_sft automatically warm-starts MuonAdamW if shards are present.
    # Only intermediate CPT saves should expose this trainer's AdamW state.
    final_state = None if kind == "cpt" else optimizer.state_dict()
    save_checkpoint(output, a.steps, model.state_dict(), final_state, metadata, tokenizer=tok)
