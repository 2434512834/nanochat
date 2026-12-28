"""Single-device continued pretraining, offline sequence KD and sigmoid DPO."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from nanochat.stage_prefetch import batches, pair_plan
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.admission import read_jsonl_snapshot
from nanochat.training_routes.decay import check_stage_lr
from nanochat.training_routes.stage_options import preference_beta
from nanochat.training_routes.experts import finish_routing
from nanochat.training_routes.update_watch import watch_updates
from nanochat.stage_objectives import dpo_margin_loss
from nanochat.common import resolve_precision_policy
from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint, save_checkpoint


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_rows(path, hashes):
    raw = Path(path).read_bytes()
    hashes[path] = hashlib.sha256(raw).hexdigest()
    rows = list(read_jsonl_snapshot(raw, path, skip_blank=True))
    if not rows:
        raise ValueError(f"{path}: expected nonempty JSONL objects")
    return rows


def field(row, name):
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty string for {name}")
    return value


def encode(row, kind, tok, limit, *, validation=False):
    # RSI rejects long documents instead of splitting a single replay item.
    if kind != "cpt":
        field(row, "prompt")
    if kind == "dpo" and field(row, "chosen").strip() == field(row, "rejected").strip():
        raise ValueError("Identical preference responses")
    mode = "distill" if kind == "kd" else kind
    chunks = encode_row(row, mode, tok, limit, validation=validation)
    examples = next(chunks)
    if next(chunks, None) is not None:
        raise ValueError("Split long documents before training")
    # GPT's native supervised loss uses -1, stage objectives use -100.
    return [(x, [-1 if t == -100 else t for t in y]) for x, y in examples]


def nll(model, example):
    x, y = (v if torch.is_tensor(v) else torch.tensor([v], device=model.get_device()) for v in example)
    return model(x, y, loss_reduction="sum")


def margin(model, pair):
    return nll(model, pair[1]) - nll(model, pair[0])


def objective(model, sample, beta):
    examples, reference = sample
    if reference is not None:
        return dpo_margin_loss(margin(model, examples), reference, beta)[0]
    return nll(model, examples[0]) / sum(t != -1 for t in examples[0][1])


from eval.stage_metrics import evaluate_post as evaluate


class ValidationRejected(ValueError):
    def __init__(self, baseline, after):
        super().__init__("Validation gate failed, checkpoint withheld")
        self.baseline = baseline
        self.after = after


def run(kind, argv=None, *, check_budget=lambda: None):
    parser = argparse.ArgumentParser(description=kind)
    add_attention_backend_argument(parser)
    from nanochat.gpu_profiles import cli, detect
    cli.add_gpu_model(parser)
    for key in ("source", "output", "train", "valid", "general"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fair-packing", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-bpb-increase", type=float, default=0.02)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", type=int)
    parser.set_defaults(beta=0.1, replay=None, replay_ratio=0.)
    if kind == "dpo":
        parser.add_argument("--beta", type=preference_beta, default=0.1)
    if kind == "cpt":
        parser.add_argument("--replay")
        parser.add_argument("--replay-ratio", type=float, default=0.)
    parser.add_argument("--continual-config")
    parser.add_argument("--cuda-graph", choices=("on", "off"), default="on")
    a = parser.parse_args(argv)
    if (a.source_step < 0 or a.steps < 1 or a.save_every < 0 or not 0 < a.lr < math.inf or
            not 0 <= a.max_bpb_increase < math.inf or
            not 0 <= a.replay_ratio < 1 or bool(a.replay) != bool(a.replay_ratio) or
            (a.resume is not None and not 0 < a.resume < a.steps)):
        parser.error("Invalid training, replay or resume parameters")

    def step_lr(step):
        return a.lr * (1 + math.cos(math.pi * (step-1)/a.steps)) / 2

    minimum_lr = step_lr(a.steps)
    check_stage_lr(a.lr, minimum_lr)
    output = Path(a.output).resolve()
    if output == Path(a.source).resolve() or (output.exists() and any(output.iterdir())):
        parser.error("Use a new output directory")
    work = (output.parent.parent / "stage_work" / output.parent.name / output.name
            if output.parent.name in ("base_checkpoints", "chatsft_checkpoints")
            else output.parent / "stage_work" / output.name)
    device = torch.device(a.device)
    profile = detect.select(a, device, parser)
    if profile and profile.attention == "sdpa" and a.attention_backend in (None, "auto"):
        a.attention_backend = "sdpa"
    torch.manual_seed(a.seed)
    model, tok, meta = build_model(a.source, a.source_step, device, "train", attention_backend=a.attention_backend,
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
    def prepare(rows, *, validation=False):
        result = []
        for row in rows:
            check_budget()
            examples = encode(row, kind, tok, model.config.sequence_len, validation=validation)
            ref = margin(model, examples).item() if kind == "dpo" else None
            result.append((examples, ref))
        return result

    model.eval()
    train = prepare(load(a.train, kind))
    replay = prepare(load(a.replay, kind)) if a.replay else []
    held = load(a.valid, kind)
    valid = prepare(held, validation=True)
    general = [(encode(r, "cpt", tok, model.config.sequence_len, validation=True)[0], len(r["text"].encode()))
               for r in load(a.general, "cpt")]
    config = {k: v for k, v in vars(a).items() if k != "resume"}
    if not a.fair_packing:
        config.pop("fair_packing")
    # Preserve pre-graph checkpoint provenance when using the original execution path.
    if device.type != "cuda" or a.cuda_graph == "off":
        config.pop("cuda_graph")
    if not a.continual_config:
        config.pop("continual_config", None)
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
        model, tok, saved = build_model(work, a.resume, device, "train", attention_backend=a.attention_backend)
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
    from nanochat.gpu_profiles.stage_graph import enable_training_graphs, graph_enabled
    if graph_enabled(a, device):
        enable_training_graphs(model)
    optimizer = model.setup_optimizer(unembedding_lr=a.lr, embedding_lr=a.lr,
                                      matrix_lr=a.lr, scalar_lr=a.lr, weight_decay=0.01,
                                      adamw_weight_decay=0.01)
    watch_updates(optimizer)
    if a.resume:
        optimizer.load_state_dict(load_optimizer_checkpoint(
            work, a.resume, device, expected_checkpoint_id=saved["checkpoint_id"],
        ))
    from nanochat.training_routes.continual import create
    continual = create(a.continual_config, model, tok, kind, meta, saved if a.resume else None)
    if continual:
        check_stage_lr(a.lr, minimum_lr * continual.decay**continual.retries)
    metadata = dict(model_config=asdict(model.config), provenance=provenance, baseline=baseline,
                    precision_policy=meta["effective_precision_policy"])
    from nanochat.training_routes.fairness import FairSampler

    def train_batches():
        queue = FairSampler(a.seed, saved["fair_state"] if a.resume else None) if a.fair_packing else None
        for index in range((a.resume or 0) + 1, a.steps + 1):
            rng = random.Random(a.seed + index)
            if queue:
                split = queue.choose(("train", "replay"), (1 - a.replay_ratio, a.replay_ratio))
                pool = replay if split == "replay" else train
                examples, ref = pool[queue.index(split, len(pool))]
            else:
                pool = replay if rng.random() < a.replay_ratio else train
                examples, ref = rng.choice(pool)
            length = sum(t != -1 for t in examples[0][1])
            yield (index, ref, length, queue.snapshot() if queue else None), pair_plan(examples)

    started = time.monotonic()
    for (step, ref, length, fair_state), tensors in batches(train_batches(), device):
        check_budget()
        for group in optimizer.param_groups:
            group["lr"] = step_lr(step)
        optimizer.zero_grad(set_to_none=True)
        loss = (objective(model, (tensors, ref), a.beta) if ref is not None
                else nll(model, tensors[0]) / length)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        if continual:
            continual.mix()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if continual:
            continual.step(optimizer)
            metadata.update(continual.metadata())
        else:
            optimizer.step()
            if model.config.experts:
                finish_routing(model)
        metadata["train_loss"] = loss.item()
        if fair_state:
            metadata["fair_state"] = fair_state
            metadata["fairness"] = FairSampler(a.seed, fair_state).report()
            metadata["fairness"]["examples_per_second"] = (step - (a.resume or 0)) / max(time.monotonic() - started, 1e-9)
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
