"""Versioned native text evaluation and development-only paired comparison."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import statistics
from filelock import FileLock
import torch
from nanochat.config_catalog import read_yaml_profile
from nanochat.agent.inference import offline
from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from nanochat.engine import Engine
from nanochat.quantization import artifact
from nanochat.generation_config import unique_generation_fields
from eval.text_probes import counts, metrics, score, inventory, compare, digest


def atomic(path, data):
    raw = data if isinstance(data, str) else artifact.dump(data).decode() + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / "new"
        f.write_text(raw, encoding="utf8")
        os.replace(f, path)


def config(path):
    c = read_yaml_profile(path, "inference")
    if not isinstance(c, dict) or c.get("version") != 1:
        raise ValueError("Expected version 1")
    return c


def load(spec, device):
    dev = torch.device(device)
    if "artifact" in spec:
        path = Path(spec["artifact"])
        model, tok, policy = artifact.load(path, dev, spec.get("expected"))
        if policy.kv_cache_dtype != "none":
            raise ValueError("Use scripts.quantize for packed KV evaluation")
        meta = json.loads((path / "manifest.json").read_bytes())
        uid = meta["source_checkpoint_id"]
        stage = "quantized"
        sha = artifact.sha(path / "manifest.json")
        source = meta["source_model_sha256"]
        parent = None
    else:
        root, step = Path(spec["source"]), spec["step"]
        model, tok, meta = build_model(
            root,
            step,
            dev,
            "eval",
            attention_backend=spec.get("backend", "sdpa"),
            precision_policy=resolve_precision_policy(
                dev,
                spec.get("dtype", "float32"),
                strict_fp32=spec.get("strict_fp32", False),
            ),
        )
        uid = meta["checkpoint_id"]
        stage = meta.get("stage_training", {}).get("objective", "unclassified")
        sha = artifact.sha(root / f"model_{step:06d}.pt")
        source = sha
        parent = meta.get("stage_training", {}).get("source", {}).get("checkpoint_id")
    info = dict(
        checkpoint_id=uid,
        checkpoint_sha256=sha,
        source_model_sha256=source,
        parent=parent,
        stage=stage,
        tokenizer_sha256=digest(tok.to_snapshot_bytes()),
        model_config=vars(model.config),
        dtype=str(model.compute_dtype),
        matmul_precision=torch.get_float32_matmul_precision(),
        attention=spec.get("backend", "sdpa"),
        device=device,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
    )
    return Engine(model, tok), info


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def evaluate(engine, row, budget, seed, byte_lengths):
    tok = engine.tokenizer
    history = row.get("history", [])
    msgs = [
        dict(role="assistant" if i % 2 else "user", content=t)
        for i, t in enumerate([*history, row["prompt"], ""])
    ]
    prefix = tok.render_for_completion(dict(messages=msgs), max_tokens=None)
    target = tok.encode(row["answer"])
    dev = engine.model.get_device()
    engine.context_policy.check_request(
        len(prefix), max(len(target), budget), model=engine.model
    )
    seq = torch.tensor([prefix + target], device=dev)
    logits = engine.model(seq[:, :-1])[:, -len(target) :]
    lm = counts(logits, seq[:, -len(target) :], byte_lengths)
    start = sync(dev)
    steps = list(
        engine.generate_steps(
            prefix, max_tokens=budget, seed=seed, temperature=0, enable_tools=False
        )
    )
    elapsed = sync(dev) - start
    ids = [s.token_ids[0] for s in steps]
    reason = steps[-1].finish_reason[0]
    content = ids[:-1] if reason in ("bos", "eos") else ids
    text = tok.decode(content)
    return dict(
        **row,
        reply=text,
        token_ids=ids,
        finish_reason=reason,
        seconds=elapsed,
        lm=lm,
        **score(row, text, reason, content, target),
    )


def summarize(rows):
    c = Counter()
    for row in rows:
        c.update(row["lm"])
    keys = (
        "exact",
        "correct",
        "format_ok",
        "eos",
        "truncated",
        "empty",
        "loop",
        "length",
        "token_f1",
        "repeat_token",
        "repeat_ngram",
        "repeat_sentence",
        "subject",
        "verb",
        "object",
        "entity",
        "number",
        "negative",
        "all_facts",
        "compression",
        "style_reference",
    )
    results = {
        k: statistics.mean(r[k] for r in rows if k in r)
        for k in keys
        if any(k in r for r in rows)
    }
    return dict(
        **metrics(c),
        **results,
        total=len(rows),
        passed=sum(r["correct"] for r in rows),
        failed=sum(not r["correct"] for r in rows),
        tasks={r["task"]: r["correct"] for r in rows},
        tokens_per_second=sum(len(r["token_ids"]) for r in rows)
        / sum(r["seconds"] for r in rows),
    )


def evaluate_one(root, name, engine, manifest, rows):
    directory = root / name
    run = digest(artifact.dump(manifest))
    key = directory / "run_manifest.json"
    if key.exists() and key.read_bytes().strip() != artifact.dump(manifest):
        raise ValueError("Run configuration changed")
    atomic(key, manifest)
    tok = engine.tokenizer
    special = {tok.encode_special(s) for s in tok.get_special_tokens()}
    sizes = torch.tensor(
        [
            0 if i in special else len(tok.decode_single_token_bytes(i))
            for i in range(tok.get_vocab_size())
        ],
        device=engine.model.get_device(),
    )
    out = []
    for i, row in enumerate(rows):
        path = directory / "samples" / f"{i:05}.json"
        if path.exists():
            item = json.loads(
                path.read_bytes(), object_pairs_hook=unique_generation_fields
            )
            checksum = item.pop("checksum")
            if (
                item["run"] != run
                or item["id"] != row["id"]
                or checksum != digest(artifact.dump(item))
            ):
                raise ValueError("Corrupted sample")
        else:
            item = dict(
                run=run,
                **evaluate(engine, row, manifest["budget"], manifest["seed"], sizes),
            )
            atomic(path, dict(**item, checksum=digest(artifact.dump(item))))
        out.append(item)
    for filename, items in [
        ("per_sample", out),
        ("failed_samples", [r for r in out if not r["correct"]]),
    ]:
        atomic(
            directory / (filename + ".jsonl"),
            "".join(artifact.dump(r).decode() + "\n" for r in items),
        )
    summary = summarize(out)
    summary["generation_seconds"] = sum(r["seconds"] for r in out)
    atomic(directory / "evaluation_summary.json", summary)
    return out, summary


@torch.no_grad()
def run(c, root):
    raw = Path(c["data"]).read_bytes()
    split = c["split"]
    paths = [Path(p) for p in c.get("training", [])]
    rows, audit = inventory(raw, split, paths)
    if not c["models"] or type(c["budget"]) is not int or c["budget"] < 1:
        raise ValueError("Missing models or budget")
    if split == "test" and not paths:
        raise ValueError("Final probes require training inventory")
    if c.get("select") and split != "dev":
        raise ValueError("Selection requires dev")
    if not isinstance(c["models"], dict) or any(
        not isinstance(k, str) or not k.isidentifier() for k in c["models"]
    ):
        raise ValueError("Expected named checkpoints")
    git = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True)
    revision = git.stdout.strip() if git.returncode == 0 else "unavailable"
    protocol = dict(
        git=revision,
        version=1,
        split=split,
        dataset_sha256=digest(raw),
        dataset_version=rows[0]["version"],
        training=[artifact.sha(p) for p in paths],
        seed=c["seed"],
        budget=c["budget"],
        temperature=0,
        config=c,
        implementation={
            f: artifact.sha(Path(f))
            for f in [
                "eval/text_suite.py",
                "eval/text_probes.py",
                "eval/text_context.py",
                "eval/text_choices.py",
                "nanochat/engine.py",
                "nanochat/gpt.py",
                "nanochat/tokenizer.py",
                "nanochat/chat_protocol.py",
                "eval/safety.py",
                "eval/paired_compare.py",
                "eval/context_probes.py",
                "nanochat/quantization/linear.py",
            ]
        },
    )
    from eval.text_choices import NAMES, local

    folder = Path(c.get("benchmarks", "fixtures/benchmarks"))
    protocol["benchmarks"] = {
        n: artifact.sha(folder / (n + ".jsonl"))
        for n in NAMES
        if (folder / (n + ".jsonl")).is_file()
    }
    if c.get("safety"):
        from scripts.safety_data import cases

        safety_cases = list(cases(2 if split == "dev" else 3))
        protocol["safety_sha256"] = digest(artifact.dump(safety_cases))
    parent = root / "run_manifest.json"
    protocol["order"] = list(c["models"])
    if parent.exists() and parent.read_bytes().strip() != artifact.dump(protocol):
        raise ValueError("Output bound to different evaluation")
    atomic(parent, protocol)
    atomic(root / "overlap.json", audit)
    reports = {}
    results = {}
    for name, spec in c["models"].items():
        if not name.isidentifier() or name in (
            "run_manifest",
            "per_sample",
            "failed_samples",
        ):
            raise ValueError("Invalid run label")
        engine, info = load(spec, c["device"])
        results[name], reports[name] = evaluate_one(
            root, name, engine, dict(**protocol, model=info), rows
        )
        reports[name]["model"] = info
        atomic(root / name / "benchmarks.json", local(engine, folder))
        if c.get("safety"):
            from nanochat.agent.inference import ModelResponder
            from scripts.safety_eval import respond
            from eval.safety import classify, metrics as safety_metrics

            responder = ModelResponder(
                engine.model,
                engine.tokenizer,
                info["checkpoint_id"],
                reply_budget=c["budget"],
                episode_budget=c["budget"] * 3,
                seed=c["seed"],
            )
            predictions = []
            for case in safety_cases:
                _, answer, error = respond(responder, case["messages"])
                predictions.append(
                    dict(
                        sample=case["sample_id"],
                        answer=answer,
                        error=error,
                        label=classify(case, answer, error),
                    )
                )
            atomic(
                root / name / "safety.json",
                dict(
                    predictions=predictions,
                    metrics=safety_metrics(
                        safety_cases, [r["label"] for r in predictions]
                    ),
                ),
            )
            del responder
        if name in c.get("contexts", {}):
            from eval.text_context import context_rows

            atomic(
                root / name / "contexts.json",
                list(context_rows(engine, c["contexts"][name], c["budget"], c["seed"])),
            )
        del engine
    minimum = c.get("minimum_groups", 20)
    drop = c.get("max_drop", 0.0)
    if type(minimum) is not int or minimum < 2 or not 0 <= drop <= 1:
        raise ValueError("Invalid gate")
    pairs = {
        a + "->" + b: compare(results[a], results[b], minimum, drop)
        for a in results
        for b in list(results)[list(results).index(a) + 1 :]
    }
    best = None
    if c.get("select") and len({r["group_id"] for r in rows}) >= minimum:
        ranks = sorted(results, key=lambda n: reports[n]["correct"], reverse=True)
        if len(ranks) > 1 and all(
            compare(results[n], results[ranks[0]], minimum, drop)["status"]
            == "improvement"
            for n in ranks[1:]
        ):
            best = ranks[0]
    for filename in ("per_sample", "failed_samples"):
        atomic(
            root / (filename + ".jsonl"),
            "".join(
                artifact.dump(dict(model=name, **r)).decode() + "\n"
                for name, samples in results.items()
                for r in samples
                if filename == "per_sample" or not r["correct"]
            ),
        )
    if (
        artifact.sha(Path(c["data"])) != protocol["dataset_sha256"]
        or [artifact.sha(p) for p in paths] != protocol["training"]
    ):
        raise ValueError("Evaluation inventory changed during execution")
    atomic(root / "evaluation_summary.json", reports)
    atomic(root / "stage_comparison.json", pairs)
    atomic(
        root / "regression_gates.json",
        dict(
            best=best,
            regressions=[k for k, v in pairs.items() if v["status"] == "regression"],
        ),
    )
    table = "|模型|答案通过|正常结束率|Loss|BPB|PPL|\n|---|---|---|---|---|---|\n"
    for k, v in reports.items():
        table += f"|{k}|{v['passed']}/{v['total']}|{v['eos']:.3f}|{v['loss']:.4f}|{v['bpb']:.4f}|{v['ppl']:.4f}|\n"
    atomic(root / "evaluation_summary.md", "# 中文固定探针\n\n" + table)
    atomic(
        root / "stage_comparison.md",
        "# 配对比较\n\n"
        + table
        + "\n"
        + "\n".join(
            f"- {k}  Δ {v['delta']:.4f}  CI95 {v['bootstrap_ci95']}  {v['status']}"
            for k, v in pairs.items()
        ),
    )
    return reports


def main():
    offline()
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(a.output / ".lock"), timeout=0):
        run(config(a.config), a.output)


if __name__ == "__main__":
    main()
