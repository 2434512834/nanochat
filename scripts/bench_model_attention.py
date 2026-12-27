"""Compare scaled attention mechanisms on the same nanochat backbone, with packed documents."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from nanochat.attention.config import RECURRENT
from nanochat.engine import KVCache
from nanochat.model_config import bind_model_config
from scripts.bench_attention import measure
from scripts.model_scale import preview_model
from scripts.scaling_law import plan
from scripts.training_cli import base_parser


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "runs/model_attention_profiles.json"
GRID = ROOT / "runs/attention_comparison.json"


def catalog(supplement=False):
    spec = json.loads(GRID.read_bytes())
    profiles = json.loads(PROFILE.read_bytes())
    if profiles["extra"].keys() & spec["variants"].keys():
        raise ValueError("Profile must not overwrite a grid entry")
    spec["variants"].update(profiles["extra"])
    if supplement:
        for key, overrides in profiles["supplement"].items():
            spec["variants"][key].update(overrides)
    jobs = dict(plan(spec, ablation=True))
    labels = {k: [v] for k, v in profiles["controls"].items()}
    for item in profiles["models"]:
        if item["case"] is not None:
            labels.setdefault(item["case"], []).append(item["model"])
    if supplement:
        labels = {k: labels[k] for k in ("baseline", *profiles["supplement"])}
    parser = base_parser()
    return {key: (names, parser.parse_args(jobs[key])) for key, names in labels.items()}


def resolve_models(jobs, names):
    aliases = {}
    for key, (labels, _) in jobs.items():
        for label in labels:
            aliases_for_row = [label, *label.split(" / ")]
            if key == "gpt-oss":
                aliases_for_row = [label, "OpenAI GPT-OSS 20B", "OpenAI GPT-OSS 120B"]
            elif key == "gemma-kv":
                aliases_for_row = [label, "Gemma 4 E2B", "Gemma 4 E4B"]
            for alias in aliases_for_row:
                aliases[alias.casefold()] = key
    keys = []
    for name in names:
        if name.casefold() not in aliases:
            raise ValueError(f"No configured attention for {name!r} in the selected comparison")
        key = aliases[name.casefold()]
        if key not in keys:
            keys.append(key)
    return keys


def policy(key, args):
    if key == "gpt-oss":
        return "sink"
    if args.attention in (*RECURRENT, "gdn+qsa"):
        return "fla"
    if args.attention in ("dsa", "gated-dsa+indexcache", "csa2"):
        return "torch"
    if args.attention in ("mha", "mqa", "gqa-2", "gqa-4", "mla"):
        return "fa2"
    return "standard"


def make_model(key, args, backend):
    torch.manual_seed(args.model_seed)
    model = preview_model(args, 32768, "bfloat16").to_empty(device="cuda")
    model.init_weights()
    model.configure_attention_backend("cuda", "fa2" if backend == "fa2" else "sdpa")
    if key == "gpt-oss":
        from scripts.attention_sink_probe import install_sinks
        install_sinks(model)
    for block in model.transformer.h:
        block.attn.full_sequence_backend = backend if backend in ("torch", "fla") else None
    return model


def batches(seed, count):
    rnd = torch.Generator(device="cuda").manual_seed(seed)
    tokens = torch.randint(32768, (count, 2, 2049), device="cuda", generator=rnd)
    boundaries = torch.tensor([[734], [1009]], device="cuda")
    docs = (torch.arange(2048, device="cuda")[None] >= boundaries).long()
    targets = tokens[:, :, 1:].clone()
    # Preserve all inputs, exclude predictions across document boundaries.
    targets[:, 0, 733] = targets[:, 1, 1008] = -1
    return tokens[:, :, :-1], targets, docs


@torch.no_grad()
def check_cache(model, x):
    cfg = model.config
    model.eval()
    cache = KVCache(2, cfg.n_kv_head, 2048, cfg.attention_head_dim, cfg.n_layer,
                    model.get_device(), model.compute_dtype, **model.kv_cache_options())
    # Uncached and cached calls use the same inference policy across profiles.
    model.configure_attention_backend("cuda", "sdpa")
    for b in model.transformer.h:
        b.attn.full_sequence_backend = None
    prompt = x[:, :257]
    reference = model(prompt, logits_mode="last").float()
    model(prompt[:, :173], kv_cache=cache, logits_mode="none")
    model(prompt[:, 173:-1], kv_cache=cache, logits_mode="none")
    last = model(prompt[:, -1:], kv_cache=cache, logits_mode="last").float()
    if cache.get_pos() != 257 or not torch.isfinite(last - reference).all():
        raise ValueError("Invalid cache output or cursor")
    return dict(kv_MiB=(cache.k_cache.nbytes + cache.v_cache.nbytes) / 2**20,
                state_MiB=sum(t.nbytes for s in cache.hybrid.values() for t in s if torch.is_tensor(t)) / 2**20,
                cache_error=float((last-reference).norm()/reference.norm()),
                greedy_matches=int((last.argmax(-1) == reference.argmax(-1)).sum()))


def run_case(key, job, backend, repeats):
    labels, args = job
    model = make_model(key, args, backend)
    cfg = model.config
    if ((cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.sequence_len, args.device_batch_size) != (8, 8, 512, 2048, 2)
            or not args.independent_documents or not args.reset_document_positions):
        raise ValueError("This comparison requires a fixed packed D8 B2 T2048 model")
    opt = model.setup_optimizer()
    inputs, targets, docs = batches(args.data_shuffle_seed, repeats + 2)
    row = dict(key=key, models=labels, backend=backend, sdpa_policy=model.attention_backend,
               params=sum(p.numel() for p in model.parameters()), sink=key == "gpt-oss",
               layers=[type(b.attn).__name__ for b in model.transformer.h],
               windows=[w[0] for w in model.window_sizes], config=bind_model_config(cfg))
    history = []

    def step():
        i = len(history)
        opt.zero_grad(set_to_none=True)
        loss = model(inputs[i], targets=targets[i], document_ids=docs, reset_document_positions=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        history.append(torch.stack((loss.detach(), norm)))
        return history[-1]

    cpu, start = time.process_time(), time.time()
    stats = measure(step, repeats)
    stop = time.time()
    row.update(stats, start=start, stop=stop, history=torch.stack(history).tolist(),
               cpu_pct=100*(time.process_time()-cpu)/(stop-start),
               tokens_s=4096000/stats["ms"], supervised_s=4094000/stats["ms"])
    with torch.no_grad():
        norms = [b.attn.c_proj.weight.float().norm() for b in model.transformer.h]
        row["projection_norm"] = torch.stack(norms).tolist()
        if not all(math.isfinite(v) and v > 0 for v in row["projection_norm"]):
            raise ValueError("Unchanged or non-finite attention projection")
        if not torch.stack([p.isfinite().all() for p in model.parameters()]).all():
            raise ValueError("Non-finite parameter")
        if key == "gpt-oss":
            row["sink_norm"] = [p.norm().item() for n,p in model.named_parameters() if "sink" in n]
            if len(row["sink_norm"]) != cfg.n_layer or min(row["sink_norm"]) <= 0:
                raise ValueError("Expected a learned sink in every layer")
        del opt
        model.zero_grad(set_to_none=True)
        row.update(check_cache(model, inputs[0]))
    return row


def fingerprint():
    digest = hashlib.sha256()
    for path in sorted([GRID, PROFILE, *(ROOT/"nanochat").rglob("*.py"), *(ROOT/"scripts").rglob("*.py")]):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def schedule(jobs, names, mode):
    if names is None:
        names = [n for n in jobs if n != "baseline"]
        random.Random(42).shuffle(names)
        names = ["baseline", *(v for i in range(0, len(names), 5) for v in [*names[i:i+5], "baseline"])]
    for key in names:
        backend = policy(key, jobs[key][1])
        if mode == "paired" and backend not in ("standard", "sink"):
            yield key, "standard"
        yield key, ("standard" if mode == "reference" and backend != "sink" else backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--names", nargs="+", help="Grid keys, e.g. baseline mha")
    subset.add_argument("--models", nargs="+", help='Display names, e.g. "GQA-2" "Qwen4" "OpenAI GPT-3"')
    parser.add_argument("--supplement", action="store_true",
                        help="Run separate Qwen4 and Kimi Pro text profiles, changing the shared backbone")
    parser.add_argument("--mode", choices=("reference", "accelerated", "paired"), default="accelerated")
    parser.add_argument("--repeats", type=int, default=5)
    opts = parser.parse_args()
    jobs = catalog(opts.supplement)
    if opts.models:
        try:
            opts.names = resolve_models(jobs, opts.models)
        except ValueError as exc:
            parser.error(str(exc))
    if opts.names and set(opts.names) - jobs.keys():
        parser.error(f"Unknown cases: {sorted(set(opts.names) - jobs.keys())}")
    if opts.repeats < 1:
        parser.error("repeats must be positive")
    torch.set_float32_matmul_precision("high")
    cases = list(schedule(jobs, opts.names, opts.mode))
    source = fingerprint()
    versions = {}
    for package in ("flash-attn", "fla-core", "triton"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    failed = []
    with opts.out.open("x", encoding="utf8") as out:
        def write(**record):
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=out, flush=True)
        write(source=source, gpu=torch.cuda.get_device_name(), python=sys.version, torch=torch.__version__,
              cuda=torch.version.cuda, packages=versions, cases=cases, repeats=opts.repeats, tf32=True,
              supplement=opts.supplement)
        for key, backend in cases:
            gc.collect()
            torch.cuda.empty_cache()
            try:
                row = run_case(key, jobs[key], backend, opts.repeats)
                write(**row)
                print(key, backend, round(row["tokens_s"]), round(row["peak_MiB"]), flush=True)
            except Exception as exc:
                write(key=key, backend=backend, error=repr(exc))
                print(key, backend, repr(exc), flush=True)
                failed.append(key)
        changed = fingerprint() != source
        write(changed=changed, failed=failed)
    if failed or changed:
        raise SystemExit(f"Failed cases {failed}, source changed {changed}")


if __name__ == "__main__":
    main()
