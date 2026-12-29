"""Measure synthetic long-context model execution and a recall probe."""

import argparse
import json
import time

import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig


@torch.inference_mode()
def recall_probe(model, length, device):
    model.eval()
    results = []
    for index, offset in enumerate((length // 16, length // 2, length * 15 // 16)):
        expected = 7 + index
        tokens = torch.randint(32, 63, (1, length), device=device)
        tokens[0, offset:offset + 2] = torch.tensor([63, expected], device=device)
        tokens[0, -1] = 63
        logits = model(tokens, logits_mode="last").reshape(1, -1)
        loss = F.cross_entropy(logits.float(), torch.tensor([expected], device=device))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite recall loss")
        results.append({"offset": offset, "expected": expected, "predicted": int(logits.argmax()),
                        "loss": float(loss)})
    return results


@torch.inference_mode()
def packed_tail_error(model, inputs, document_ids):
    """Compare every hidden position of the isolated tail with a separate forward."""
    model.eval()
    midpoint = inputs.size(1) // 2
    packed = model(inputs, document_ids=document_ids, logits_mode="hidden")[:, midpoint:].contiguous()
    independent = model(inputs[:, midpoint:].contiguous(), logits_mode="hidden")
    torch.testing.assert_close(packed, independent, atol=2e-3, rtol=3e-2)
    return float((packed.float() - independent.float()).abs().max())


def benchmark(length, device, *, packed=False):
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)
    config = GPTConfig(sequence_len=length, vocab_size=64, n_embd=64, n_layer=1,
                       n_head=1, n_kv_head=1, attention_variant="gdn", compute_dtype="bfloat16")
    with torch.device(device):
        model = GPT(config)
        model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    optimizer = model.setup_optimizer(unembedding_lr=1e-4, embedding_lr=1e-4,
                                      matrix_lr=1e-4, scalar_lr=1e-4, weight_decay=0.)
    inputs = torch.randint(64, (1, length), device=device)
    targets = (inputs + 1) % 64
    document_ids = None
    if packed:
        document_ids = (torch.arange(length, device=device) >= length // 2).to(torch.int32)[None, :]
        targets[0, length // 2 - 1] = -1
    optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()
    loss = model(inputs, targets, document_ids=document_ids)
    torch.cuda.synchronize(device)
    forward = time.perf_counter() - start
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    torch.cuda.synchronize(device)
    backward = time.perf_counter() - start - forward
    optimizer.step()
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device)
    loss_value = float(loss.detach())
    optimizer.zero_grad(set_to_none=True)
    del targets, loss, optimizer
    isolation_error = packed_tail_error(model, inputs, document_ids) if packed else None
    del inputs, document_ids
    recall = recall_probe(model, length, device)
    return {
        "length": length, "gpu": torch.cuda.get_device_name(device), "packed": packed,
        "gdn_backend": model.transformer.h[0].attn.last_gdn_backend,
        "train_loss": loss_value, "forward_s": forward, "backward_s": backward,
        "update_s": seconds, "supervised_tokens_s": (length - int(packed)) / seconds,
        "train_peak_bytes": peak, "recall": recall,
        "packed_tail_max_abs_error": isolation_error,
        "recall_hits": sum(case["expected"] == case["predicted"] for case in recall),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", nargs="+", type=int)
    parser.add_argument("--packed", action="store_true", help="Train with two isolated documents per sequence")
    args = parser.parse_args()
    if any(length < 64 for length in args.lengths):
        parser.error("Context lengths must be at least 64")
    if not torch.cuda.is_available():
        parser.error("This benchmark requires CUDA")
    for length in args.lengths:
        print(json.dumps(benchmark(length, torch.device("cuda"), packed=args.packed), sort_keys=True), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
