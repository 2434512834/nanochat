"""Warm up DSA indexers on a JSONL of independent text documents."""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.attention.indexer_loss import IndexTeacher
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.common import resolve_precision_policy
from nanochat.model_config import bind_model_config
from nanochat.training_routes.admission import parse_training_row, validate_declared_split
from nanochat.training_routes.experts import SparseExperts, finish_routing
from nanochat.training_routes.parallel import checkpoint_weights


def document_windows(ids, capacity):
    if len(ids) < 2 or capacity < 2:
        raise ValueError("Need at least two tokens")
    yield ids[:capacity]


def run(evaluate=False):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    if evaluate:
        p.add_argument("--distance-bounds", type=int, nargs="+", default=(),
                       help="Report sparse teacher recall in bands such as 0–127, 128–511 and 512+")
    if not evaluate:
        p.add_argument("--cuda-graph", choices=("on", "off"), default="on")
        p.add_argument("--compute-dtype", choices=("bfloat16", "float32"),
                       help="Training compute precision (default: inherit from the source checkpoint)")
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--continual-config",type=Path)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--convert-top-k", type=int)
        p.add_argument("--conversion-seed", type=int,
                       help="Seed for new indexer parameters during dense-to-DSA conversion")
        p.add_argument("--lm-weight", type=float, default=0.)
        p.add_argument("--initial-k", type=int)
        p.add_argument("--dense-warmup", action="store_true", help="Run dense attention while fitting only indexers")
        p.add_argument("--selected-only", action="store_true", help="Distill on selected positions during sparse training")
        p.add_argument("--sparse-weight", type=float, default=1.,
                       help="KL multiplier for queries with more visible keys than the current budget")
        p.add_argument("--validation", type=Path)
        p.add_argument("--strict-data-isolation", action="store_true")
        p.add_argument("--min-mass", type=float, default=0.)
        p.add_argument("--expected-steps", type=int)
    p.add_argument("--expert-parallel", action="store_true")
    a = p.parse_args()
    from nanochat.training_routes.parallel import StageGroup
    a.parallel = "data" if a.expert_parallel else "single"
    group = StageGroup(a)
    try:
        if a.expert_parallel and group.size < 2:
            p.error("Use torchrun with at least two processes")
        a.device = group.device
        return _execute(a, p, group, evaluate)
    finally:
        group.close()


def _execute(a, p, group, evaluate):
    ops_started = time.monotonic()
    options = {"expert_group": group} if a.expert_parallel else {}
    device = torch.device(a.device)
    if not evaluate and a.compute_dtype is not None:
        options.update(precision_policy=resolve_precision_policy(device, a.compute_dtype),
                       allow_precision_change=True)
    model, tok, meta = build_model(a.source_dir, a.source_step, device,
                                   "eval" if evaluate else "train", **options)
    if not evaluate and a.conversion_seed is not None and a.convert_top_k is None:
        p.error("--conversion-seed requires --convert-top-k")
    if not evaluate and a.convert_top_k is not None:
        from dataclasses import replace
        cfg = model.config
        if cfg.attention_variant or cfg.dsa_top_k or cfg.qsa_budget or not 2 <= a.convert_top_k < cfg.sequence_len:
            p.error("Conversion requires dense attention and a budget below context length")
        model.config = replace(cfg, dsa_top_k=a.convert_top_k, dsa_mla=cfg.use_mla, use_mla=False)
        bind_model_config(model.config)
        a.conversion_seed = 42 if a.conversion_seed is None else a.conversion_seed
        if not 0 <= a.conversion_seed < 2**63:
            p.error("--conversion-seed must be a nonnegative signed 64-bit integer")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(a.conversion_seed)
            for i, block in enumerate(model.transformer.h):
                sparse = DeepSeekSparseAttention(model.config, i).to(a.device)
                missing, extra = sparse.load_state_dict(block.attn.state_dict(), strict=False)
                if extra or not missing or any(not k.startswith("index_") for k in missing):
                    raise ValueError("Incompatible dense attention weights")
                block.attn = sparse
        model.configure_attention_backend(torch.device(a.device))
    model.eval().requires_grad_(False)
    weight = getattr(a, "sparse_weight", 1.)
    if not 0 < weight < float("inf"):
        p.error("--sparse-weight must be finite and positive")
    from nanochat.gpu_profiles.stage_graph import graph_enabled
    observer = IndexTeacher(not evaluate, weight, selected_only=getattr(a, "selected_only", False),
                           cuda_graph=graph_enabled(a, a.device, group.size),
                           distance_bounds=getattr(a, "distance_bounds", ()))
    layers = [m for m in model.modules() if isinstance(m, DeepSeekSparseAttention)]
    dense_warmup = getattr(a, "dense_warmup", False)
    if dense_warmup and (a.lm_weight or a.selected_only):
        p.error("--dense-warmup requires index-only training on dense support")
    params = []
    for layer in layers:
        layer.dense_warmup = dense_warmup
        # Keep eval semantics for the teacher, but release gathered K/V during the LM forward.
        layer.kl_only_indexer = getattr(a, "selected_only", False)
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
        strict = a.strict_data_isolation or os.getenv("NANOCHAT_STRICT_DATA_ISOLATION") == "1"
        history, data_bindings = None, {}
        if strict:
            from nanochat.training_routes.data_exposure import checkpoint_history, require_strict_history

            if not a.validation:
                p.error("Strict Indexer data isolation requires a validation file")
            history = checkpoint_history(meta)
            require_strict_history(history)
        if a.validation:
            from nanochat.training_routes.pipeline_audit import audit_stage_splits

            data_bindings = audit_stage_splits(
                [dict(name="indexer", mode="cpt", args=["--train", str(a.data), "--validation", str(a.validation)])],
                history=history, session_isolation=strict,
                continual_paths=(a.continual_config,) if strict and a.continual_config else (),
            )["indexer"]
        if a.initial_k is not None and a.initial_k < final:
            p.error("initial-k must be >= checkpoint budget")
        if not 0 <= a.lm_weight < float("inf") or not 0 < a.lr < float("inf"):
            p.error("Invalid LM weight or learning rate")
        trainable = list(model.parameters()) if a.lm_weight else params
        routers = [m for m in model.modules() if isinstance(m, SparseExperts) and m.bias_rate] if a.lm_weight else []
        opt = torch.optim.AdamW([v.requires_grad_() for v in trainable], lr=a.lr)
        continual = None
        if a.continual_config:
            from nanochat.training_routes.continual import create
            for layer in layers:
                layer.observer = None
            continual = create(a.continual_config,model,tok,"indexer",meta)
            if (strict and continual and (continual.contract.get("teacher") or {}).get(
                    "checkpoint_id", meta["checkpoint_id"]) != meta["checkpoint_id"]):
                raise ValueError("Strict Indexer replay requires verified teacher exposure")
            for layer in layers:
                if not layer.reuse:
                    layer.observer = observer
    with a.data.open() as f:
        capacity = model.config.sequence_len

        def encode_document(line):
            row = parse_training_row(line)
            if not evaluate:
                validate_declared_split(row, False)
            return tok.encode(row["text"])

        count = sum(1 for line in filter(str.strip, f)
                    for _ in document_windows(encode_document(line), capacity))
        f.seek(0)
        if not evaluate and a.expected_steps is not None and count != a.expected_steps:
            p.error("Expected one training window per planned step")
        if not count:
            p.error("Empty dataset")
        from nanochat.stage_prefetch import Matrix, batches

        def documents():
            index = 0
            for line in filter(str.strip, f):
                ids = encode_document(line)
                for window in document_windows(ids, capacity):
                    index += 1
                    yield (index, len(ids) - len(window)), Matrix([window])

        started = time.monotonic()
        total_targets = 0
        effective_updates = skipped_updates = 0
        if not evaluate:
            from nanochat.training_ops.runtime import operations, Controls
            controls = Controls(operations(), "indexer", os.environ.get("NANOCHAT_BASE_DIR", a.output_dir),
                                group.rank, group.size, device, ops_started, None, checkpoint_dir=a.output_dir)
            if controls.timed:
                per_token = model.estimate_flops(sequence_len=capacity)
        for (step, cropped), tokens in batches(documents(), a.device):
            if not evaluate:
                if controls.timed:
                    step_start = time.monotonic()
                    if not controls.reserve(tokens.shape[1] * group.size, group.size, per_token):
                        controls.close()
                        raise SystemExit(130)
                opt.zero_grad(set_to_none=True)
                for layer in layers:
                    layer.top_k = final + ((a.initial_k or final)-final)*(count-effective_updates-1)//max(count-1, 1)
            with torch.no_grad():
                model(tokens, logits_mode="hidden")
            metrics = observer.summary()
            if not evaluate:
                effective_queries = metrics["effective_queries"]
                for v in params:
                    v.grad.div_(metrics["queries"] + (weight-1.) * metrics["sparse_queries"])
                if continual and not a.lm_weight:
                    name, (replay_ids, _) = continual.sample()
                    primary = [v.grad for v in params]
                    opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        model(continual.transfer.stage(torch.tensor([replay_ids])), logits_mode="hidden")
                    report = observer.summary()
                    if continual.ratio == 1:
                        effective_queries = 0
                    if continual.ratio:
                        effective_queries += report["effective_queries"]
                    divisor = report["queries"] + (weight-1.) * report["sparse_queries"]
                    for v,grad in zip(params,primary):
                        v.grad.mul_(continual.ratio/divisor).add_(grad,alpha=1-continual.ratio)
                    continual.last = dict(domain=name,ratio=continual.ratio,loss=report["kl"])
                if a.lm_weight:
                    for layer in layers:
                        layer.observer = None
                    # Preserve eval kernels while collecting only LM and replay gradients.
                    for router in routers:
                        router.record_eval_routes = True
                    try:
                        loss = model(tokens[:, :-1], targets=tokens[:, 1:])
                        (loss * a.lm_weight).backward()
                        metrics["lm_loss"] = loss.detach().item()
                        if continual:
                            continual.mix()
                    finally:
                        for router in routers:
                            router.record_eval_routes = False
                        for layer in layers:
                            if not layer.reuse:
                                layer.observer = observer
                if not a.lm_weight:
                    # All ranks decide together before any rank enters gradient collectives.
                    if group.size > 1:
                        total = torch.tensor(effective_queries, device=device, dtype=torch.int64)
                        torch.distributed.all_reduce(total)
                        effective_queries = total.item()
                    if not effective_queries:
                        skipped_updates += 1
                        if controls.timed:
                            controls.complete(time.monotonic() - step_start, tokens.shape[1] * group.size,
                                              0, group.size, per_token)
                        elif controls.config:
                            controls.progress()
                        print(json.dumps(dict(step=step, budget=layers[0].top_k, update_applied=False,
                                              effective_updates=effective_updates, **metrics), allow_nan=False))
                        continue
                if a.expert_parallel:
                    # Preserve one document per update. Expert gradients have
                    # already crossed ranks during the reverse token exchange.
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            if ".mlp.experts." not in name:
                                torch.distributed.all_reduce(param.grad)
                            param.grad.div_(group.size)
                if a.expert_parallel and a.lm_weight:
                    from nanochat.training_routes.parallel import clip_expert_gradients
                    clip_expert_gradients(model, 1.)
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
                if continual:
                    # Domain checks must use the deployed sparse budget and no observer gradients.
                    for layer in layers:
                        layer.observer = None
                        layer.top_k = final
                        layer.dense_warmup = False
                    opt.param_groups[0]["lr"] = a.lr
                    continual.step(opt)
                    for layer in layers:
                        layer.dense_warmup = dense_warmup
                        if not layer.reuse:
                            layer.observer = observer
                else:
                    opt.step()
                    if routers:
                        finish_routing(model)
                effective_updates += 1
                metrics.update(update_applied=True, effective_updates=effective_updates)
                if controls.timed:
                    controls.complete(time.monotonic() - step_start, tokens.shape[1] * group.size,
                                      (tokens.shape[1] - 1) * group.size, group.size, per_token)
                elif controls.config:
                    controls.progress()
            total_targets += tokens.shape[1] - 1
            metrics.update(cropped_tokens=cropped, targets_per_second=total_targets / max(time.monotonic() - started, 1e-9))
            print(json.dumps(dict(step=step, budget=layers[0].top_k, **metrics), allow_nan=False))
    if not evaluate:
        if not effective_updates or (a.expected_steps is not None and effective_updates != a.expected_steps):
            controls.close()
            raise ValueError(f"Indexer update budget not met: {effective_updates} effective updates "
                             f"across {count} windows ({skipped_updates} skipped); no checkpoint published")
        fields = {k: meta[k] for k in ("precision_policy", "chat_protocol") if k in meta}
        from nanochat.training_routes.decay import base_optimizer_lineage
        fields.update(base_optimizer_lineage(meta))
        if a.compute_dtype is not None:
            fields["precision_policy"] = meta["effective_precision_policy"]
        fields.update(bind_model_config(model.config), step=effective_updates, indexer_parent=meta["checkpoint_id"],
                      indexer_effective_updates=effective_updates, indexer_skipped_updates=skipped_updates,
                      indexer_windows=count)
        if continual:
            fields.update(continual.metadata())
        from eval.fixed_scoring import sha256_file
        for layer in layers:
            layer.dense_warmup = False
        fields["indexer_dense_warmup"] = dense_warmup
        fields["indexer_selected_only"] = getattr(a, "selected_only", False)
        fields["indexer_lm_weight"] = a.lm_weight
        fields["indexer_conversion_seed"] = a.conversion_seed
        fields["indexer_sparse_weight"] = weight
        fields["indexer_train_sha256"] = sha256_file(a.data)
        if a.validation:
            observer.train = False
            validation_windows = 0
            validation_documents = 0
            first_windows = []
            with torch.no_grad(), a.validation.open() as stream:
                for line in filter(str.strip, stream):
                    validation_documents += 1
                    row = parse_training_row(line)
                    validate_declared_split(row, True)
                    for window, ids in enumerate(document_windows(tok.encode(row["text"]), capacity)):
                        start = len(observer.rows)
                        model(torch.tensor([ids], device=a.device), logits_mode="hidden")
                        validation_windows += 1
                        if window == 0:
                            first_windows.extend(observer.rows[start:])
            quality = observer.summary()
            if validation_windows == validation_documents:
                first_quality = quality.copy()
            else:
                observer.rows.extend(first_windows)
                first_quality = observer.summary()
            quality.update(windows=validation_windows, first_window=first_quality, top_k=final,
                           tail_windows=validation_windows - validation_documents)
            fields["indexer_validation_sha256"] = sha256_file(a.validation)
            fields["indexer_quality"] = quality
            print(json.dumps(quality, allow_nan=False))
            if quality["sparse_mass"] is None or quality["sparse_mass"] < a.min_mass:
                raise ValueError("Indexer validation coverage below min-mass")
        if strict:
            from nanochat.training_routes.data_exposure import PROTOCOL, native_record, source_record

            if any(fields[f"indexer_{label}_sha256"] != digest for label, (_, digest) in data_bindings.items()):
                raise ValueError("Indexer input changed after the split audit")
            sources = [native_record(label, path, digest, "cpt")
                       for label, (path, digest) in data_bindings.items()]
            if continual:
                for domain in continual.contract["files"].values():
                    for split, item in domain.items():
                        role = "REPLAY_TRAIN" if split == "train" else "STAGE_VALIDATION"
                        sources.append(source_record(item["path"], item["sha256"], role, "cpt"))
            fields["local_data_exposure"] = {"protocol": PROTOCOL, "strict": True, "complete": True,
                                             "sources": sources}
            fields["data_exposure_parent"] = {"checkpoint_dir": str(a.source_dir.resolve()),
                                               "checkpoint_id": meta["checkpoint_id"], "step": a.source_step}
        weights = checkpoint_weights(model)
        fields.update(controls.metadata())
        try:
            if group.rank == 0:
                save_checkpoint(a.output_dir, effective_updates, weights, None, fields, tokenizer=tok)
        finally:
            controls.close()


if __name__ == "__main__":
    run()
