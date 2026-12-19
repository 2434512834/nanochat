"""Warm up DSA indexers on a JSONL of independent text documents."""
import argparse
import json
from pathlib import Path

import torch

from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.attention.indexer_loss import IndexTeacher
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.model_config import bind_model_config
from nanochat.training_routes.parallel import checkpoint_weights


def run(evaluate=False):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    if not evaluate:
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--initial-k", type=int)
        p.add_argument("--validation", type=Path)
        p.add_argument("--min-mass", type=float, default=0.)
        p.add_argument("--expected-steps", type=int)
    a = p.parse_args()
    model, tok, meta = build_model(a.source_dir, a.source_step, torch.device(a.device),
                                   "eval" if evaluate else "train")
    model.eval().requires_grad_(False)
    observer = IndexTeacher(not evaluate)
    layers = [m for m in model.modules() if isinstance(m, DeepSeekSparseAttention)]
    params = []
    for layer in layers:
        if not layer.reuse:
            layer.observer = observer
            params.extend(v for k, v in layer.named_parameters() if k.startswith("index_"))
    if not params:
        p.error("Requires a DSA checkpoint")
    final = layers[0].top_k
    if not evaluate:
        if a.output_dir.resolve() == a.source_dir.resolve() or not 0 < a.lr < float("inf"):
            p.error("Use a separate output directory and positive finite learning rate")
        if not 0 <= a.min_mass <= 1 or (a.min_mass and not a.validation):
            p.error("min-mass needs a validation set and must be in [0,1]")
        if a.validation:
            from nanochat.training_routes.pipeline_audit import audit_stage_splits
            audit_stage_splits([dict(name="indexer", mode="cpt",
                                     args=["--train", str(a.data), "--validation", str(a.validation)])])
        if a.initial_k is not None and a.initial_k < final:
            p.error("initial-k must be >= checkpoint budget")
        opt = torch.optim.AdamW([v.requires_grad_() for v in params], lr=a.lr)
    with a.data.open() as f:
        count = sum(1 for line in f if line.strip())
        f.seek(0)
        if not evaluate and a.expected_steps is not None and count != a.expected_steps:
            p.error("Expected one training document per planned step")
        if not count:
            p.error("Empty dataset")
        for step, line in enumerate(filter(str.strip, f), 1):
            ids = tok.encode(json.loads(line)["text"])[:model.config.sequence_len]
            if len(ids) < 2:
                raise ValueError("Need at least two tokens")
            if not evaluate:
                opt.zero_grad(set_to_none=True)
                for layer in layers:
                    layer.top_k = final + ((a.initial_k or final)-final)*(count-step)//max(count-1, 1)
            with torch.no_grad():
                model(torch.tensor([ids], device=a.device), logits_mode="hidden")
            metrics = observer.summary()
            if not evaluate:
                for v in params:
                    v.grad.div_(metrics["queries"])
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
            print(json.dumps(dict(step=step, budget=layers[0].top_k, **metrics), allow_nan=False))
    if not evaluate:
        fields = {k: meta[k] for k in ("precision_policy", "chat_protocol") if k in meta}
        fields.update(bind_model_config(model.config), step=count, indexer_parent=meta["checkpoint_id"])
        from nanochat.fixed_eval import sha256_file
        fields["indexer_train_sha256"] = sha256_file(a.data)
        if a.validation:
            observer.train = False
            with torch.no_grad(), a.validation.open() as stream:
                for line in filter(str.strip, stream):
                    ids = tok.encode(json.loads(line)["text"])[:model.config.sequence_len]
                    if len(ids) <= final:
                        raise ValueError("Validation must exercise sparse selection beyond final budget")
                    model(torch.tensor([ids], device=a.device), logits_mode="hidden")
            quality = observer.summary()
            fields["indexer_validation_sha256"] = sha256_file(a.validation)
            fields["indexer_quality"] = quality
            print(json.dumps(quality, allow_nan=False))
            if quality["attention_mass"] < a.min_mass:
                raise ValueError("Indexer validation coverage below min-mass")
        save_checkpoint(a.output_dir, count, checkpoint_weights(model), None, fields, tokenizer=tok)


if __name__ == "__main__":
    run()
