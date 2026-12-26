"""Single-process LCCC training arm. Run via pairs.sh on a single visible A800."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import pyarrow.parquet as pq
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import detect, runtime
from nanochat.tokenizer import RustBPETokenizer, get_token_bytes
from nanochat.training_routes.update_watch import watch_updates
from scripts.training_cli import base_parser

B, T = 2, 256
DEVICE = torch.device("cuda")


def fingerprint(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def data(path, tok, count):
    length = count * B * T + 1
    ids = []
    bos = tok.get_bos_token_id()
    for shard in sorted(path.glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(2048, columns=["text"]):
            for text in batch.column(0).to_pylist():
                ids.append(bos)
                ids.extend(tok.encode(text))
                if len(ids) >= length:
                    t = torch.tensor(ids[:length], device=DEVICE)
                    x, y = t[:-1].view(count, B, T), t[1:].view(count, B, T)
                    return x, y.masked_fill(y == bos, -1), (x == bos).cumsum(-1)
    raise ValueError("Not enough training text")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/hy-tmp/datasets/LCCC-Base/parquet/lccc_base"))
    parser.add_argument("--tokenizer", type=Path, default=Path("/hy-tmp/lccc-bpe/tokenizer"))
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    a = parser.parse_args()
    assert os.environ.get("TORCH_COMPILE_DISABLE") == "1"
    assert torch.cuda.device_count() == 1
    init = time.perf_counter()
    torch.manual_seed(42)
    n = a.warmup + a.steps
    tok = RustBPETokenizer.from_directory(a.tokenizer)
    train = data(a.data / "train", tok, n)
    dev = data(a.data / "val", tok, 8)
    token_bytes = get_token_bytes(device="cuda", tokenizer=tok)
    data_sha = fingerprint((*train, *dev))
    effective = [int(v) for v in (train[1] != -1).sum((1, 2)).tolist()]
    assert min(effective) > 0
    cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=512, sequence_len=T,
                    vocab_size=tok.get_vocab_size(), ffn_hidden_dim=1408, ffn_activation="swiglu",
                    dsa_top_k=128, dsa_score_gap=4, embedding_precision="C", compute_dtype="bfloat16")
    m = GPT(cfg).to(DEVICE)
    m.init_weights()
    m.configure_attention_backend(DEVICE, "sdpa")
    args = base_parser().parse_args(["--gpu-model=a800", "--device-batch-size=2", "--cuda-graph=off",
                                     "--compile-projection=off", "--compile-rmsnorm=off", "--fused-ce=off",
                                     "--independent-documents", "--recompute=off"])
    profile = detect.select(args, DEVICE, parser)
    config = runtime.configure(m, args, DEVICE, False, profile)
    assert not config["graph"] and not config["fused_ce"] and config["expert_layers"] == 0
    opt = m.setup_optimizer(matrix_lr=.001, embedding_lr=.005, unembedding_lr=.0003, scalar_lr=.01)
    opt.muon_update_chunk = 0
    opt.set_gradient_policy(1.)
    watch_updates(opt)
    m.train()
    initial = fingerprint(m.parameters())
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i, (x, y, docs) in enumerate(zip(*train, strict=True)):
        if i == a.warmup:
            with (a.out.with_suffix(".gpu")).open("x") as f:
                monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu",
                                            "--format=csv,noheader,nounits", "-lms", "200"], stdout=f)
            cpu = time.process_time()
            measure = time.perf_counter()
        tick = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = m(x, y, document_ids=docs)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
        torch.cuda.synchronize()
        times.append(time.perf_counter()-tick)
    end = time.perf_counter()
    cpu_pct = 100 * (time.process_time()-cpu)/(end-measure)
    monitor.terminate()
    monitor.wait()
    gpu = [int(k) for k in a.out.with_suffix(".gpu").read_text().split() if k.isdigit()]
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    final = fingerprint(m.parameters())
    assert initial != final and torch.isfinite(torch.stack(losses)).all()
    m.eval()
    with torch.no_grad():
        nats = byte_count = tokens = 0
        for x, y, docs in zip(*dev, strict=True):
            scored = (y >= 0) & (token_bytes[y.clamp_min(0)] > 0)
            score_y = y.masked_fill(~scored, -1)
            nats += m(x, score_y, document_ids=docs, loss_reduction="sum").double().item()
            byte_count += token_bytes[y[scored]].sum().item()
            tokens += int(scored.sum())
    window = times[a.warmup:]
    quantiles = statistics.quantiles(window, n=100, method="inclusive")
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, params=sum(p.numel() for p in m.parameters()),
                  switches=config["switches"], data=data_sha, initial=initial, final=final,
                  input_tps=B*T*a.steps/(end-measure), effective_tps=sum(effective[a.warmup:])/(end-measure),
                  mean_ms=1000*statistics.mean(window), cv=statistics.pstdev(window)/statistics.mean(window),
                  p50_ms=quantiles[49]*1000, p95_ms=quantiles[94]*1000, p99_ms=quantiles[98]*1000,
                  cpu_pct=cpu_pct, gpu_pct=statistics.mean(gpu), gpu_samples=len(gpu),
                  allocated=allocated, reserved=reserved, loss=nats/tokens, bpb=nats/byte_count/math.log(2),
                  val_bytes=byte_count, elapsed=end-start, timed=end-measure, compile_s=0.,
                  run_s=time.perf_counter()-init, warmup=a.warmup, steps=a.steps, times=times,
                  train_losses=torch.stack(losses).tolist())
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()

