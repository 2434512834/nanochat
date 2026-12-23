"""Offline CPU reasoning experiment with the unmodified Nanochat SFT trainer."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from .reasoning import MODES, SOURCE, audit, cases, prompt, target


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _write(path, text):
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _weight_digest(model):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode())
        digest.update(p.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _chat(question, reply=""):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]}


def _prepare(root, cfg, splits):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.tokenizer import RustBPETokenizer

    # Shared train-only tokenizer and init across arms. Dev/test never contribute merges.
    tok = RustBPETokenizer.train_from_iterator(
        (t for r in splits["train"] for m in MODES for t in (prompt(r, m), target(r, m))), cfg.vocab)
    modes = MODES if cfg.arm == "mixed" else (cfg.arm,)
    hashes = {}
    for split, rows in splits.items():
        hashes[split] = _write(root / f"{split}.jsonl", "".join(_json(r) + "\n" for r in rows))
        if split == "test":
            continue
        entries = []
        for row in rows:
            for mode in modes:
                q, a = prompt(row, mode), target(row, mode)
                ids, mask = tok.render_conversation(_chat(q, a))
                prefix = tok.render_for_completion(_chat(q))
                if (len(ids) > cfg.context or ids[:len(prefix)] != prefix or any(mask[:len(prefix)])
                        or sum(mask) != len(ids) - len(prefix) or sum(mask) < 2):
                    raise ValueError(f"Unusable SFT example {row['id']} {mode}")
                entries.append(dict(sample_id=f"{row['id']}.{mode}", turns=[q, a], text=q + "\n" + a))
        path = root / "sft" / ("val" if split == "dev" else split)
        path.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(entries), path / "dialogues.parquet")
        hashes[f"{split}_pairs"] = hashlib.sha256(_json(entries).encode()).hexdigest()
    config = GPTConfig(sequence_len=cfg.context, vocab_size=tok.get_vocab_size(), n_layer=cfg.depth,
                       n_head=cfg.width // 32, n_kv_head=1, n_embd=cfg.width, ffn_hidden_dim=2 * cfg.width,
                       window_pattern="L", embedding_precision="C", compute_dtype="float32")
    torch.manual_seed(cfg.seed)
    model = GPT(config)
    model.init_weights()
    hashes["initial_parameters"] = _weight_digest(model)
    save_checkpoint(root / "base_checkpoints" / "reason", 0, model.state_dict(), None,
                    {"model_config": asdict(config), "training_schedule": {"total_batch_size": cfg.batch*cfg.context}},
                    tokenizer=tok)
    return hashes, model


def _train(root, cfg):
    tokens = cfg.batch * cfg.context
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--model-tag=reason", "--model-step=0",
        f"--sft-dataset-path={root / 'sft'}", f"--max-seq-len={cfg.context}", f"--device-batch-size={cfg.batch}",
        f"--total-batch-size={tokens}", f"--num-iterations={cfg.steps}", "--eval-every=-1",
        f"--eval-tokens={tokens * 4}", "--timing-warmup-steps=0", "--chatcore-every=-1",
        "--save-every=0", "--load-optimizer=0", "--min-val-examples=1", "--min-val-targets=1",
        "--min-val-task-examples=1", f"--sft-shuffle-seed={cfg.seed}", "--isolate-conversations=1",
        "--reset-conversation-positions=1", f"--matrix-lr={cfg.matrix_lr}",
        f"--embedding-lr={cfg.embedding_lr}", f"--unembedding-lr={cfg.head_lr}",
    ]
    # Local source SHA is recorded instead of invoking an external VCS.
    entry = ("import runpy, nanochat.run_identity as identity; identity._git_revision=lambda root:None; "
             "runpy.run_module('scripts.chat_sft',run_name='__main__')")
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_RUN_ID=uuid4().hex,
               NANOCHAT_DTYPE="float32", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
               TORCH_COMPILE_DISABLE="1", NANOCHAT_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    with (root / "sft.log").open("x") as out:
        subprocess.run([sys.executable, "-c", entry, *args], env=env, check=True,
                       stdout=out, stderr=subprocess.STDOUT)
    return args


def _load(root, cfg, base):
    import torch
    from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint

    folder = root / "chatsft_checkpoints" / "reason"
    path, = folder.glob("run_records/*/*/events.jsonl")
    events = [json.loads(line) for line in path.read_text().splitlines()]
    updates = [v for v in events if v["event"] == "update"]
    if ([v["step"] for v in updates] != list(range(1, cfg.steps + 1))
            or not all(math.isfinite(v["window_ce"]) and v["valid_targets"] > 0 for v in updates)):
        raise ValueError("Invalid training trajectory")
    gradients = [v["gradient_stats"]["global_grad_norm"] for v in updates if v["gradient_stats"]]
    if not gradients or not all(math.isfinite(g) and g > 0 for g in gradients):
        raise ValueError("No usable gradient diagnostics")
    cpu = torch.device("cpu")
    model, tok, meta = build_model(folder, cfg.steps, cpu, "eval", attention_backend="sdpa")
    opt = load_optimizer_checkpoint(folder, cfg.steps, cpu)
    state = [t for entry in opt["state"].values() for t in entry.values() if torch.is_tensor(t)]
    if not state or not all(torch.isfinite(t).all() for t in state):
        raise ValueError("Missing or invalid optimizer buffers")
    initial = dict(base.named_parameters())
    delta = sum((p.detach().double()-initial[k].detach().double()).square().sum().item()
                for k, p in model.named_parameters()) ** 0.5
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("No finite model update")
    seconds = sum(v["step_seconds"] for v in updates)
    labels = sum(v["valid_targets"] for v in updates)
    stats = dict(checkpoint_id=meta["checkpoint_id"], tokenizer_sha256=meta["tokenizer"]["sha256"],
                 step=cfg.steps, first_ce=updates[0]["window_ce"], last_ce=updates[-1]["window_ce"],
                 sample_grad_norm_every_10=gradients, delta_l2=delta, optimizer_tensors=len(state),
                 supervised_tokens=labels, nominal_tokens=sum(v["nominal_tokens"] for v in updates),
                 update_seconds=seconds, supervised_tokens_per_second=labels/seconds)
    return model, tok, stats


def run(cfg):
    import torch
    from .reason_eval import evaluate, engine_draw

    if any(k in os.environ for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK")):
        raise ValueError("This CPU experiment requires a single standalone process")
    if cfg.width % 32 or cfg.steps < 10 or min(cfg.batch, cfg.context, cfg.depth, cfg.width, cfg.budget) <= 0:
        raise ValueError("Positive sizes, width multiple of 32 and >=10 updates required")
    torch.set_num_threads(1)
    root = Path(cfg.run_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    splits = {k: cases(k) for k in ("train", "dev", "test")}
    sizes = audit(splits)
    hashes, base = _prepare(root, cfg, splits)
    started = time.monotonic()
    args = _train(root, cfg)
    train_seconds = time.monotonic() - started
    model, tok, stats = _load(root, cfg, base)
    hashes["final_parameters"] = _weight_digest(model)
    started = time.monotonic()
    records, metrics = evaluate(splits["test"], engine_draw(model, tok), budget=cfg.budget,
                                seed=cfg.seed, self_correction=cfg.self_correction)
    latency = time.monotonic() - started
    hashes["predictions"] = _write(root / "predictions.jsonl", "".join(_json(v) + "\n" for v in records))
    # Fixed in-sample controls are never pooled with held-out generalization.
    controls = [r for r in splits["train"] if r["instance"] in (1, 2)]
    seen, seen_metrics = evaluate(controls, engine_draw(model, tok), budget=cfg.budget,
                                  seed=cfg.seed, self_correction=cfg.self_correction)
    hashes["controls"] = _write(root / "controls.jsonl", "".join(_json(v) + "\n" for v in seen))
    hashes["code"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in Path(__file__).parent.glob("reason*.py")}
    summary = dict(source=SOURCE, counts=sizes, sha256=hashes, arguments=vars(cfg),
                   sft_args=args, generation="greedy, tools disabled, EOS included",
                   torch=torch.__version__, model=asdict(model.config), training=stats,
                   train_seconds=train_seconds, generation_seconds=latency, metrics=metrics, controls=seen_metrics,
                   evaluated_utc=datetime.now(timezone.utc).isoformat())
    pending = root / "summary.partial"
    _write(pending, _json(summary) + "\n")
    pending.rename(root / "summary.json")
    print(_json(dict(training=stats, metrics=metrics)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="New directory, never reused")
    parser.add_argument("--arm", choices=(*MODES, "mixed"), default="mixed")
    for option, default in dict(steps=150, seed=42, depth=2, width=64, batch=2, context=256,
                                budget=64, vocab=1024, embedding_lr=0.025, head_lr=0.004,
                                matrix_lr=0.02).items():
        parser.add_argument("--" + option.replace("_", "-"), type=type(default), default=default)
    parser.add_argument("--self-correction", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
