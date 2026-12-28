"""Offline text branch probes. A failed case is recorded and fails the run."""
import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from nanochat.attention.config import ATTENTION_CHOICES, ATTENTION_KV_HEADS, BLOCKS, BUDGETED, PATTERNS, VARIANTS
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from scripts.bench_attention import EXTRA_CASES
from scripts.validation.training import _exact

CASES = {
    "mha": {}, "gqa-4": {"n_kv_head": 4}, "gqa-2": {"n_kv_head": 2},
    "mqa": {"n_kv_head": 1}, "mla": {"use_mla": True}, "dsa": {"dsa_top_k": 8},
    "dsa-mla": {"dsa_top_k": 8, "dsa_mla": True},
    "gated-full-gqa": {"n_kv_head": 2, "attention_output_gate": True},
    "swa-full-gqa": {"n_kv_head": 2, "window_pattern": "SSSL", "short_window": 16},
    "mla+gated-dsa+indexcache": dict(attention_variant="gated-dsa+indexcache", dsa_mla=True, sparse_budget=8),
    "gdn+qsa": {"qsa_budget": 8},
    **{v: dict(attention_variant=v, sparse_budget=(2 if v in BLOCKS else 8) if v in BUDGETED else 128,
               attention_block_size=4 if v in (*BLOCKS, *PATTERNS, "chunked+nope") else 16,
               n_kv_head=ATTENTION_KV_HEADS.get(v, 8)) for v in VARIANTS},
    "gated": {"attention_output_gate": True},
    "local": {"window_pattern": "SSSL", "short_window": 16},
    "control": {"conditional_embedding": True}, "swiglu": {"ffn_activation": "swiglu"},
    "situ": {"ffn_activation": "situ"}, "geglu": {"ffn_activation": "geglu"},
    "moe": {"experts": 4, "expert_top_k": 2, "shared_expert": True},
    "bigram": {"ngram_buckets": 257},
    **{f"residual-{v}": {"residual_mode": v}
       for v in ("learned", "attention", "attention-gated", "streams")},
    **{f"rope-{v}": {"rope_mode": v, "rope_factor": 2.} for v in ("linear", "ntk", "yarn")},
    **{f"gqa-rope-{v}": {"n_kv_head": 2, "position": {
        "mode": "native" if v == 1 else "hprope", "base": 1000000, "partial_rotary_factor": v}}
       for v in (1., .5, .25, .125)},
    "gqa-swiglu-control": {"n_kv_head": 2, "ffn_activation": "swiglu",
                            "conditional_embedding": True},
}


def probe(name, device, seed):
    torch.manual_seed(seed)
    options = dict(n_embd=128, n_head=8, n_kv_head=8, vocab_size=256,
                   n_layer=8 if "+" in name else 6, sequence_len=64, compute_dtype="float32")
    options.update(CASES[name])
    cfg = GPTConfig(**options)
    m = GPT(cfg).to(device)
    m.init_weights()
    m.configure_attention_backend(device, "sdpa")
    args = {"control_level": 2} if cfg.conditional_embedding else {}
    opt = mixed_optimizer(m, lr=.001)
    batches = torch.randint(256, (4, 2, 34), device=device)
    before = [[p.detach().clone() for p in b.attn.parameters()] for b in m.transformer.h]
    losses, norms = [], []

    def step(ids):
        opt.zero_grad(set_to_none=True)
        loss = m(ids[:, :-1], ids[:, 1:], **args)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return loss.item(), norm.item()

    for i, ids in enumerate(batches):
        loss, norm = step(ids)
        losses.append(loss)
        norms.append(norm)
        if i == 1:
            saved = copy.deepcopy((m.state_dict(), opt.state_dict()))
    changed = [any(not torch.equal(p, old) for p, old in zip(b.attn.parameters(), initial))
               for b, initial in zip(m.transformer.h, before)]
    if not all(changed) or not all(torch.isfinite(p).all() for p in m.parameters()):
        raise ValueError(f"nonfinite parameter or unchanged attention layer: {changed}")
    final = copy.deepcopy(m.state_dict())
    final_opt = copy.deepcopy(opt.state_dict())
    m.load_state_dict(saved[0])
    opt.load_state_dict(saved[1])
    replay = [step(ids)[0] for ids in batches[2:]]
    exact = replay == losses[2:] and all(torch.equal(v, final[k]) for k, v in m.state_dict().items())
    _exact(opt.state_dict(), final_opt, "optimizer")
    m.eval()
    with torch.no_grad():
        x = batches[0, :, :-1]
        full = m(x, **args)
        cache = KVCache(2, cfg.n_kv_head, 64, cfg.attention_head_dim, cfg.n_layer,
                        device, m.compute_dtype, **m.kv_cache_options())
        chunks = torch.cat([m(z, kv_cache=cache, **args) for z in x.split([1, 15, 16, 1], 1)], 1)
        delta = (chunks-full).abs()
        future = x.clone()
        future[:, 17:] = (future[:, 17:] + 1) % 256
        causal = torch.equal(m(future, **args)[:, :17], full[:, :17])
    return dict(params=sum(p.numel() for p in m.parameters()), config=options,
                layers=[type(b.attn).__name__ for b in m.transformer.h],
                loss=losses, norm=norms, updated=changed, replay=exact, causal=causal,
                cache_max=delta.max().item(), cache_mean=delta.mean().item(),
                cache_relative=(delta.norm()/full.norm()).item(),
                cache_ok=torch.allclose(chunks, full, atol=1e-6, rtol=1e-6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--variant", choices=CASES, action="append")
    group.add_argument("--attention-only", action="store_true", help="Probe every attention benchmark case")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted((root/"nanochat").rglob("*.py")) + [Path(__file__)]:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    host = torch.cuda.get_device_name() if args.device == "cuda" else platform.platform()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True).stdout.strip()
    digest.update((root / "scripts/validation/training.py").read_bytes())
    digest.update(str((revision, host, torch.__version__, torch.version.cuda, sys.version,
                       args.seed, args.device)).encode())
    failed = False
    names = (*ATTENTION_CHOICES, *EXTRA_CASES) if args.attention_only else (args.variant or CASES)
    for name in names:
        out = args.output_dir / f"{name}-{digest.hexdigest()}.json"
        signature = out.with_suffix(".sha256")
        if args.resume and out.exists() and signature.exists():
            raw = out.read_bytes()
            valid = hashlib.sha256(raw).hexdigest() == signature.read_text()
            result = json.loads(raw) if valid else {}
            if (result.get("status") == "PASS" and result.get("name") == name
                    and result.get("fingerprint") == digest.hexdigest()):
                continue
        result = dict(name=name, device=args.device, seed=args.seed, host=host,
                      fingerprint=digest.hexdigest(), status="FAIL")
        try:
            result.update(probe(name, args.device, args.seed))
            if all(result[k] for k in ("causal", "cache_ok", "replay")):
                result["status"] = "PASS"
            json.dumps(result, allow_nan=False)
        except Exception as error:
            result = {k: result[k] for k in ("name", "device", "seed", "fingerprint")}
            result.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        failed |= result["status"] != "PASS"
        tmp = out.with_suffix(f".{time.time_ns()}.tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(out)
        signature.write_text(hashlib.sha256(out.read_bytes()).hexdigest())
        print(name, result["status"], result.get("error", result.get("cache_max")), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
