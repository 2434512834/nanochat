"""Measure synthetic long-context execution and an untrained recall diagnostic."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig


def real_recall_probe(work, length, *, seeds=(43, 917), checkpoint_step=3):
    """Evaluate held-out keyed recall against a real document background."""
    # Import the training runner's compatibility layer for older cloud images.
    from scripts import accept_real_long_context  # noqa: F401
    work = Path(work)
    device = torch.device("cuda")
    tokens = torch.load(work / "tokens.pt", map_location="cpu", weights_only=True)
    if tokens.numel() < length:
        raise ValueError("Background document is shorter than the probe")
    from nanochat.tokenizer import RustBPETokenizer
    tokenizer = RustBPETokenizer.from_snapshot_bytes((work / "tokenizer.json").read_bytes())
    config = GPTConfig(sequence_len=length, vocab_size=tokenizer.get_vocab_size(),
                       n_embd=32, n_layer=1, n_head=1, n_kv_head=1,
                       attention_variant="gdn", compute_dtype="bfloat16")
    with torch.device(device):
        model = GPT(config)
        model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    state = torch.load(work / "checkpoint-1048576.pt", map_location=device, weights_only=False)
    if state["step"] != checkpoint_step:
        raise ValueError("Unexpected checkpoint step")
    model.load_state_dict(state["model"])
    model.eval()
    results = []
    background = tokens[:length].to(device)[None, :]
    with torch.inference_mode():
        for seed in seeds:
            rng = torch.Generator(device=device).manual_seed(seed)
            for depth, offset in ((0.0625, length // 16), (0.5, length // 2),
                                  (0.9375, length * 15 // 16)):
                key = int(torch.randint(265, config.vocab_size, (), device=device, generator=rng))
                value = int(torch.randint(265, config.vocab_size, (), device=device, generator=rng))
                probe = background.clone()
                probe[0, offset:offset + 3] = torch.tensor((256, key, value), device=device)
                probe[0, -2:] = torch.tensor((256, key), device=device)
                logits = model(probe, logits_mode="last").reshape(-1)
                prediction = int(logits.argmax())
                results.append({"seed": seed, "depth": depth, "offset": offset,
                                "key": key, "expected": value, "predicted": prediction,
                                "correct": prediction == value})
    return {"length": length, "checkpoint_step": checkpoint_step,
            "background": "Gutenberg ID 100", "cases": results,
            "fixed_hits": sum(x["correct"] for x in results if x["seed"] == seeds[0]),
            "held_out_hits": sum(x["correct"] for x in results if x["seed"] == seeds[1]),
            "short_context_capability_required": True,
            "backend": model.transformer.h[0].attn.last_gdn_backend}


@torch.inference_mode()
def recall_probe(model, length, device, *, seed=43):
    model.eval()
    results = []
    generator = torch.Generator(device=device).manual_seed(seed)
    for index, offset in enumerate((length // 16, length // 2,
                                    min(length * 15 // 16, length - 5))):
        key = int(torch.randint(1, 32, (), device=device, generator=generator))
        expected = int(torch.randint(1, 32, (), device=device, generator=generator))
        tokens = torch.randint(32, 63, (1, length), device=device, generator=generator)
        tokens[0, offset:offset + 3] = torch.tensor([63, key, expected], device=device)
        tokens[0, -2:] = torch.tensor([63, key], device=device)
        logits = model(tokens, logits_mode="last").reshape(1, -1)
        loss = F.cross_entropy(logits.float(), torch.tensor([expected], device=device))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite recall loss")
        results.append({"offset": offset, "seed": seed, "key": key, "expected": expected,
                        "predicted": int(logits.argmax()), "loss": float(loss)})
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
    held_out = recall_probe(model, length, device, seed=917)
    return {
        "length": length, "gpu": torch.cuda.get_device_name(device), "packed": packed,
        "gdn_backend": model.transformer.h[0].attn.last_gdn_backend,
        "train_loss": loss_value, "forward_s": forward, "backward_s": backward,
        "update_s": seconds, "supervised_tokens_s": (length - int(packed)) / seconds,
        "train_peak_bytes": peak, "recall": recall, "held_out_recall": held_out,
        "recall_interpretation": "Untrained model; random successor training does not teach keyed retrieval",
        "background_kind": "synthetic_random_tokens",
        "packed_tail_max_abs_error": isolation_error,
        "recall_hits": sum(case["expected"] == case["predicted"] for case in recall),
        "held_out_recall_hits": sum(case["expected"] == case["predicted"] for case in held_out),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", nargs="+", type=int)
    parser.add_argument("--packed", action="store_true", help="Train with two isolated documents per sequence")
    parser.add_argument("--real-work", help="Probe a trained checkpoint with the real Gutenberg token cache")
    args = parser.parse_args()
    if any(length < 64 for length in args.lengths):
        parser.error("Context lengths must be at least 64")
    if not torch.cuda.is_available():
        parser.error("This benchmark requires CUDA")
    for length in args.lengths:
        result = (real_recall_probe(args.real_work, length) if args.real_work else
                  benchmark(length, torch.device("cuda"), packed=args.packed))
        print(json.dumps(result, sort_keys=True), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
