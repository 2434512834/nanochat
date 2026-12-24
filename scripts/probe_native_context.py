"""Run a real update on a single, unpadded, fully causal synthetic sequence.

The tiny model tests kernel and optimizer feasibility only. It cannot establish
retrieval quality, throughput, or the memory needs of a production model.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import RoPEConfig, bind_model_config


def probe(length, device, seed=42):
    device = torch.device(device)
    if type(length) is not int or length < 2 or device.type not in ("cpu", "cuda"):
        raise ValueError("Expected length >= 2 on CPU or CUDA")
    cuda = device.type == "cuda"
    if not cuda and length > 4096:
        raise ValueError("CPU probe limited to 4096 positions to avoid quadratic attention buffers")
    if cuda:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The CUDA probe requires BF16")
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    cfg = GPTConfig(sequence_len=length, n_layer=1, n_head=1, n_kv_head=1, n_embd=64,
                    vocab_size=128, ffn_hidden_dim=128, window_pattern="L", embedding_precision="C",
                    compute_dtype="bfloat16" if cuda else "float32",
                    position=RoPEConfig(initial_max_position=min(1024, length)))
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    model.init_weights()
    model.fused_softcap_ce = False
    backend = model.configure_attention_backend(device, "fa2-torch" if cuda else "sdpa")
    optimizer = model.setup_optimizer(matrix_optimizer="adamw", matrix_lr=0.001)
    tokens = torch.randint(cfg.vocab_size, (1, length + 1), device=device)
    head = model.lm_head.weight
    before = head.detach().clone()
    if cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    loss = model(tokens[:, :-1], targets=tokens[:, 1:])
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    delta = (head.detach() - before).float().norm().item()
    if not (math.isfinite(loss.item()) and math.isfinite(delta) and delta > 0 and grad.item() > 0
            and model.cos.size(1) == length):
        raise RuntimeError("No finite update at the requested native context length")
    return dict(length=length, supervised_tokens=length, seed=seed, backend=backend,
                device=torch.cuda.get_device_name(device) if cuda else "cpu",
                torch_version=str(torch.__version__), loss=loss.item(), grad_norm=grad.item(),
                lm_head_delta=delta, elapsed_seconds=time.perf_counter() - start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                **bind_model_config(cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file with one record per update")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as report:
        for length in args.lengths:
            result = probe(length, args.device, args.seed)
            print(json.dumps(result, allow_nan=False), file=report, flush=True)
            print(length, result["loss"], result["lm_head_delta"], flush=True)


if __name__ == "__main__":
    main()
