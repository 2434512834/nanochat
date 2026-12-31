"""Frozen GPT readout for paired, outcome and cumulative step supervision."""
import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import build_model
from nanochat.readout import pooled_features, process_runs
from nanochat.training_routes.admission import (
    REWARD_QUESTION_NORMALIZATION, SplitGuard, preference_prompt, prompt_key, questions, required_text,
    reward_question_key,
)
from scripts.post_train import read_rows


@torch.no_grad()
def feature(model, ids, start):
    x = ids if torch.is_tensor(ids) else torch.tensor([ids], device=next(model.parameters()).device)
    if x.size(1) > model.config.sequence_len:
        raise ValueError("Reward context too long")
    if not 0 < start < x.size(1) - 1:
        raise ValueError("Empty reward response")
    return model(x, logits_mode="hidden")[0, start:-1].float().mean(0)


def examples(row, kind):
    if kind == "pair":
        a, b = (required_text(row[k], k) for k in ("chosen", "rejected"))
        if prompt_key(a) == prompt_key(b):
            raise ValueError("Equal preference replies")
        yield [a, b], 1
    elif kind == "outcome":
        yield [required_text(row["response"], "response")], row["label"]
    else:
        steps, labels = row["completions"], row["labels"]
        if not isinstance(steps, list) or not steps or not isinstance(labels, list):
            raise ValueError("Expected steps and labels")
        prefix = []
        for step, label in zip(steps, labels, strict=True):
            prefix.append(required_text(step, "step"))
            yield ["\n".join(prefix)], label


def _feature_inputs(tok, rows, kind, length):
    for row in rows:
        if kind == "quality":
            tokens = tok.encode(required_text(row["text"], "text"))
            if not tokens or len(tokens) > length or type(row["label"]) not in (int, bool) or row["label"] not in (0, 1):
                raise ValueError("Need a nonempty in-context document and binary quality label")
            yield tokens, 0, len(tokens), row["label"]
            continue
        prompt = preference_prompt(row["prompt"])
        prefix = tok.render_for_completion({"messages": prompt + [{"role": "assistant", "content": ""}]})
        start = len(prefix)
        for replies, label in examples(row, kind):
            if type(label) not in (bool, int) or label not in (0, 1):
                raise ValueError("Expected binary reward")
            for reply in replies:
                ids, mask = tok.render_conversation({"messages": prompt + [{"role": "assistant", "content": reply}]})
                if ids[:start] != prefix or not all(mask[start:]):
                    raise ValueError("Reward prefix differs from online completion context")
                if len(ids) > length:
                    raise ValueError("Reward context too long")
                if not 0 < start < len(ids) - 1:
                    raise ValueError("Empty reward response")
                yield ids, start, len(ids) - 1, label


def _serial_pairs(model, source):
    from nanochat.stage_prefetch import Matrix, batches

    # Keep both responses in one prefetch slot even with one sequence per
    # forward. Only copy the pooled vectors back after both forwards.
    plans = (((a[1], b[1]), (Matrix([a[0]]), Matrix([b[0]])))
             for a, b in zip(source, source, strict=True))
    differences = []
    for (start_a, start_b), (a, b) in batches(plans, next(model.parameters()).device):
        left, right = feature(model, a, start_a), feature(model, b, start_b)
        differences.append((left - right).cpu())
    if not differences:
        raise ValueError("Expected at least one preference pair")
    return torch.stack(differences), [1] * len(differences)


@torch.no_grad()
def features(model, tok, rows, kind, *, batch_size=1, share_process_prefixes=False, process_stats=None):
    if type(share_process_prefixes) is not bool or (share_process_prefixes and kind != "process"):
        raise ValueError("Prefix sharing requires a process reward head")
    length = model.config.sequence_len
    serial_pair = kind == "pair" and type(batch_size) is int and batch_size == 1
    if share_process_prefixes:
        runs = (run for row in rows for run in process_runs(_feature_inputs(tok, [row], kind, length)))
        x, labels = pooled_features(model, runs, batch_size=batch_size, pooling="process", stats=process_stats)
    else:
        source = _feature_inputs(tok, rows, kind, length)
        if serial_pair:
            x, labels = _serial_pairs(model, source)
        else:
            x, labels = pooled_features(model, source, batch_size=batch_size)
    if kind == "pair" and not serial_pair:
        # Pair only after concatenation. Odd batch sizes may split a pair.
        x = x[::2] - x[1::2]
        labels = labels[::2]
    if kind == "pair" and not torch.isfinite(x).all():
        raise ValueError("Nonfinite preference difference")
    return x, torch.tensor(labels, dtype=torch.float32)


def calibration(logits, labels, bins=10):
    """Equal-width probability bins, evaluated on the validation split."""
    probabilities = logits.double().sigmoid()
    indices = (probabilities * bins).long().clamp_max(bins - 1)
    errors = probabilities - labels.double()
    residual = errors.new_zeros(bins).scatter_add_(0, indices, errors)
    return dict(brier=errors.square().mean().item(), ece=residual.abs().sum().item() / len(labels),
                bins=bins, validation_examples=len(labels))


def fit(train, valid, kind, epochs):
    x, y = train
    if epochs < 1 or (kind != "pair" and y.unique().numel() < 2):
        raise ValueError("Need positive epochs and both binary classes")
    if kind == "pair" and not x.any():
        raise ValueError("Indistinguishable preference features")
    head = torch.nn.Linear(x.size(1), 1, bias=kind != "pair")
    torch.nn.init.zeros_(head.weight)
    if head.bias is not None:
        torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=0.01)
    best = None
    started = time.monotonic()
    for epoch in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(x).flatten(), y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite reward training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            logits = head(valid[0]).flatten()
            val = F.binary_cross_entropy_with_logits(logits, valid[1])
            if not torch.isfinite(val):
                raise ValueError("Nonfinite validation loss")
            if best is None or val.item() < best["loss"]:
                best_logits = logits.clone()
                margin = logits * (2 * valid[1] - 1)
                best = {"epoch": epoch+1, "loss": val.item(), "accuracy": ((margin.sign()+1)/2).mean().item(),
                        "weight": head.weight[0].clone(), "bias": 0. if head.bias is None else head.bias.item()}
    best["calibration"] = calibration(best_logits, valid[1])
    best["training_examples"] = len(y)
    best["example_visits"] = len(y) * epochs
    best["fit_examples_per_second"] = len(y) * epochs / max(time.monotonic() - started, 1e-9)
    return best


def load_head(path, source_id, device, kinds=("pair", "outcome"), *, width=None):
    raw = Path(path).read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not source_id or not isinstance(state, dict) or state.get("source") != source_id
            or state.get("kind") not in kinds):
        raise ValueError("Expected matching reward head and checkpoint")
    share = state.get("share_process_prefixes", False)
    if type(share) is not bool or (share and state["kind"] != "process"):
        raise ValueError("Invalid process prefix policy in reward readout")
    weight, bias = state.get("weight"), state.get("bias")
    if (not isinstance(weight, torch.Tensor) or weight.layout != torch.strided
            or weight.ndim != 1 or not weight.numel() or (width is not None and weight.numel() != width)
            or weight.dtype != torch.float32 or not torch.isfinite(weight).all()
            or type(bias) not in (float, int) or not abs(bias) <= torch.finfo(torch.float32).max):
        raise ValueError("Invalid reward readout")
    return state, hashlib.sha256(raw).hexdigest(), weight.to(device)


def _save_head(path, result):
    # A failed serialization must not occupy the final name or block a retry.
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "head.pt"
        with staged.open("xb") as f:
            torch.save(result, f)
        os.link(staged, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--kind", choices=["pair", "outcome", "process", "quality"], required=True)
    for key in ("train", "validation", "output"):
        p.add_argument("--" + key, required=True)
    from nanochat.training_routes.admission import parse_training_row
    p.add_argument("--expected-data-sha256", type=parse_training_row, help=argparse.SUPPRESS)
    p.add_argument("--strict-data-isolation", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--feature-batch-size", type=int, default=1,
                   help="Maximum number of independent sequences per frozen model forward")
    p.add_argument("--share-process-prefixes", action="store_true",
                   help="Reuse aligned, cumulative process steps in a dense causal GPT. Rounding may differ.")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.share_process_prefixes and a.kind != "process":
        p.error("--share-process-prefixes requires --kind process")
    hashes = {}
    validation = read_rows(a.validation, hashes)
    train = read_rows(a.train, hashes)
    role_hashes = {label: hashes[getattr(a, label)] for label in ("train", "validation")}
    if a.expected_data_sha256 is not None and role_hashes != a.expected_data_sha256:
        raise ValueError("Reward training inputs differ from the split audit")
    mode = "cpt" if a.kind == "quality" else "dpo"
    guard = SplitGuard(mode, include_documents=True, reward=True, session_isolation=True)
    for row in validation:
        guard.check(row, True)
    strict = a.strict_data_isolation or os.environ.get("NANOCHAT_STRICT_DATA_ISOLATION") == "1"
    if not strict:
        for row in train:
            guard.check(row, False)
    model, tok, meta = build_model(a.source_dir, a.source_step, torch.device(a.device), "eval")
    if not meta.get("checkpoint_id"):
        raise ValueError("Expected versioned source")
    if strict:
        from nanochat.training_routes.data_exposure import (
            TEST_ROLES, check_sources, checkpoint_history, require_strict_history, require_test_independence,
        )

        history = checkpoint_history(meta)
        require_strict_history(history)
        protected = set()
        check_sources((item for item in history["sources"] if item["data_role"] in TEST_ROLES),
                      protected, train=False)
        require_test_independence(guard.held_out, protected)
        guard.held_out.update(protected)
        check_sources(history["sources"], guard.held_out, train=True)
        check_sources(history["sources"], guard.held_out, train=False)
        for row in train:
            guard.check(row, False)
    process_stats = {"train": {}, "validation": {}}

    def extract(rows, split):
        return features(model, tok, rows, a.kind, batch_size=a.feature_batch_size,
                        share_process_prefixes=a.share_process_prefixes, process_stats=process_stats[split])

    result = fit(extract(train, "train"), extract(validation, "validation"), a.kind, a.epochs)
    result["feature_batch_size"] = a.feature_batch_size
    if a.share_process_prefixes:
        result.update(share_process_prefixes=True, process_readout=process_stats)
    print(json.dumps({k: v for k, v in result.items() if k != "weight"}))
    from data.session_identity import SESSION_VERSION, compact_hash
    from nanochat.training_routes.data_exposure import PROTOCOL, native_record
    prompts = [text for r in train + validation
               for text in questions(r["text" if a.kind == "quality" else "prompt"], key=lambda value: value)]
    result.update(source=meta["checkpoint_id"], inputs=hashes, kind=a.kind,
                  data_exposure={"protocol": PROTOCOL, "strict": strict, "sources": [
                      native_record(label, getattr(a, label), digest, mode, reward=True)
                      for label, digest in role_hashes.items()]},
                  prompts=[prompt_key(text).hex() for text in prompts],
                  reward_question_normalization=REWARD_QUESTION_NORMALIZATION,
                  reward_prompts=[reward_question_key(text).hex() for text in prompts],
                  session_isolation=SESSION_VERSION, compact_prompts=[compact_hash(text) for text in prompts])
    _save_head(Path(a.output), result)


if __name__ == "__main__":
    main()
