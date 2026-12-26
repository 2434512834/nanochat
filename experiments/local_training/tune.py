"""Offline search for the DSA selector QK matrix product. Never applies winners globally."""
import argparse
import hashlib
import itertools
import json
import platform
import statistics
import subprocess
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _dots(Q, K, Result, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    batch = tl.program_id(2)
    i = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    j = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dot = tl.full((BLOCK_M, BLOCK_N), 0., tl.float32)
    for tile in range(tl.cdiv(D, BLOCK_K)):
        k = tile * BLOCK_K + tl.arange(0, BLOCK_K)
        qv = tl.load(Q + (batch*M+i[:, None])*D+k[None, :], (i[:, None] < M) & (k[None, :] < D), 0.)
        kv = tl.load(K + (batch*N+j[:, None])*D+k[None, :], (j[:, None] < N) & (k[None, :] < D), 0.)
        dot = tl.dot(qv, tl.trans(kv), dot)
    # Match bmm's BF16 rounding before scaling. Small differences can change top-k ties.
    scaled = dot.to(tl.bfloat16).to(tl.float32) * D ** -.5
    tl.store(Result + (batch*M+i[:, None])*N+j[None, :], scaled, (i[:, None] < M) & (j[None, :] < N))


def identity(shape):
    sources = [Path(__file__), Path("nanochat/attention/indexed_train.py"),
               Path("nanochat/attention/sparse_cuda.py"), Path("nanochat/attention/dsa.py")]
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    return dict(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__), triton=triton.__version__, cuda=torch.version.cuda,
                driver=driver, python=platform.python_version(), dtype="bfloat16", shape=list(shape),
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})


def cache_name(key):
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return "sm%d%d-%s.json" % (*key["capability"], fingerprint)


def search(shape, path):
    key = identity(shape)
    path.mkdir(parents=True, exist_ok=True)
    output = path / cache_name(key)
    if output.exists():
        data = json.loads(output.read_text())
        if data["identity"] != key or not data.get("trials") or "winner" not in data:
            raise ValueError("Invalid tuning record")
        return data
    if key["capability"] not in ([8, 0], [8, 9]):
        raise ValueError("Only SM80 and SM89 are in the tuning matrix")
    torch.manual_seed(2026)
    b, m, n, d = shape
    q, k = (torch.randn(b, rows, d, device="cuda", dtype=torch.bfloat16) for rows in (m, n))
    ref = torch.bmm(q, k.transpose(1, 2)) * d ** -.5
    out = torch.empty_like(ref)
    trials = []

    def measure(config, fn):
        if not torch.equal(fn(), ref):
            trials.append(dict(config=config, status="REJECTED_ROUNDING"))
            return
        samples = []
        for _ in range(3):
            for _ in range(20):
                fn()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                fn()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop)/30)
        trials.append(dict(config=config, status="MEASURED", ms=samples, median=statistics.median(samples)))

    measure("bmm", lambda: torch.bmm(q, k.transpose(1, 2), out=out).mul_(d ** -.5))
    for bm, bn, bk, warps, stages in itertools.product((32, 64), (32, 64), (16, 32), (2, 4, 8), (2, 3, 4, 5)):
        options = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)

        def run():
            _dots[(triton.cdiv(m, bm), triton.cdiv(n, bn), b)](q, k, out, m, n, d, **options)
            return out
        measure(options, run)
    winner = min((t for t in trials if "median" in t), key=lambda t: t["median"])
    result = dict(identity=key, trials=trials, winner=winner)
    # Publish a complete record without replacing another process's measurements.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path, mode="w") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.flush()
        output.hardlink_to(f.name)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--shape", nargs=4, type=int, default=(2, 1024, 2048, 32), metavar=("B", "M", "N", "D"))
    a = p.parse_args()
    if min(a.shape) <= 0:
        p.error("positive dimensions required")
    print(search(tuple(a.shape), a.cache)["winner"])
