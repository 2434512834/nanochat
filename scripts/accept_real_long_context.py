"""Run real single-document next-token updates at increasing context lengths."""

import argparse
import json
import math
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

# Older cloud images lack the public hook name used by this repository. The
# project itself still requires torch 2.9.1; record the runtime in every result.
if not hasattr(torch.nn.Module, "register_load_state_dict_pre_hook"):
    def _register_pre_hook(self, hook):
        return self._register_load_state_dict_pre_hook(hook, with_module=True)
    torch.nn.Module.register_load_state_dict_pre_hook = _register_pre_hook
    _torch_mm = torch.mm
    def _mm_compat(left, right, *, out_dtype=None, **kwargs):
        if out_dtype is not None:
            return _torch_mm(left.to(out_dtype), right.to(out_dtype), **kwargs)
        return _torch_mm(left, right, **kwargs)
    torch.mm = _mm_compat

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256


LENGTHS = (8192, 32768, 131072, 524288, 1048576)


def prepare_tokens(parquet, work, vocab_size):
    work.mkdir(parents=True, exist_ok=True)
    token_file, tokenizer_file = work / "tokens.pt", work / "tokenizer.json"
    if token_file.exists() and tokenizer_file.exists():
        tokenizer = RustBPETokenizer.from_snapshot_bytes(tokenizer_file.read_bytes())
        tokens = torch.load(token_file, map_location="cpu", weights_only=True)
    else:
        table = pq.read_table(parquet, columns=["text"])
        if table.num_rows != 1:
            raise ValueError("Expected exactly one continuous document")
        text = table.column("text")[0].as_py()
        tokenizer = RustBPETokenizer.train_from_iterator([text], vocab_size)
        tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        tokenizer_file.write_bytes(tokenizer.to_snapshot_bytes())
        torch.save(tokens, token_file)
    if tokens.numel() < max(LENGTHS) + 1:
        raise ValueError(f"Only {tokens.numel()} tokens; need {max(LENGTHS) + 1}")
    return tokens, tokenizer


def one_step(model, optimizer, tokens, length, device):
    x = tokens[:length].to(device)[None, :]
    y = tokens[1:length + 1].to(device)[None, :]
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    loss = model(x, y)
    torch.cuda.synchronize(device)
    forward_s = time.perf_counter() - start
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    torch.cuda.synchronize(device)
    backward_s = time.perf_counter() - start - forward_s
    gradients = [p.grad.detach().float() for p in model.parameters() if p.grad is not None]
    grad_norm = math.sqrt(sum(float(g.square().sum()) for g in gradients))
    trainable = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in trainable]
    optimizer.step()
    torch.cuda.synchronize(device)
    update_l2 = math.sqrt(sum(float((p.detach().float() - old.float()).square().sum())
                              for p, old in zip(trainable, before)))
    elapsed = time.perf_counter() - start
    return {"length": length, "loss": float(loss.detach()), "grad_norm": grad_norm,
            "parameter_update_l2": update_l2,
            "supervised_tokens": length, "tokens_per_second": length / elapsed,
            "forward_seconds": forward_s, "backward_seconds": backward_s,
            "step_seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "attention_backend": model.transformer.h[0].attn.last_gdn_backend}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--length", type=int, required=True, choices=LENGTHS)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=1024)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda")
    tokens, tokenizer = prepare_tokens(args.parquet, args.work, args.vocab_size)
    config = GPTConfig(sequence_len=args.length, vocab_size=tokenizer.get_vocab_size(),
                       n_embd=32, n_layer=1, n_head=1, n_kv_head=1,
                       attention_variant="gdn", compute_dtype="bfloat16")
    with torch.device(device):
        model = GPT(config)
        model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    optimizer = model.setup_optimizer(unembedding_lr=1e-4, embedding_lr=1e-4,
                                      matrix_lr=1e-4, scalar_lr=1e-4, weight_decay=0.)
    checkpoint = args.work / f"checkpoint-{args.length}.pt"
    step = 0
    if args.resume:
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state["tokenizer_sha256"] != tokenizer_sha256(tokenizer):
            raise ValueError("Tokenizer changed since checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
    for _ in range(args.steps):
        result = one_step(model, optimizer, tokens, args.length, device)
        step += 1
        result.update(step=step, resumed=args.resume, gpu=torch.cuda.get_device_name(device),
                      torch_version=torch.__version__, model_parameters=sum(p.numel() for p in model.parameters()),
                      source_tokens=int(tokens.numel()), tokenizer_sha256=tokenizer_sha256(tokenizer))
        print(json.dumps(result), flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "tokenizer_sha256": tokenizer_sha256(tokenizer)}, checkpoint)


if __name__ == "__main__":
    main()
