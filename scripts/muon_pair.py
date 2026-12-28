"""Controlled D32 equivalence probe. No production checkpoints or publication."""

import argparse
import gc
import json
import math
import os
import tempfile
import time
from pathlib import Path

import torch

from nanochat.dataloader import (
    tokenizing_distributed_data_loader_with_state_bos_bestfit as make_loader,
)
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_config import BASE_DEFAULT_DATA_RATIO, base_batch_lr_scale
from scripts.ampere_verify import identical, tensor_digest
from scripts.d32_preflight import resolve
from scripts.model_scale import build_model_meta
from scripts.training_cli import base_parser


def probe_lr_multiplier(step, steps):
    """Preserve this equivalence probe's fixed historical curve."""
    points = ((0, 0.05), (0.05, 1), (0.7, 1), (1, 0.1))
    fraction = min(1., step / max(1, steps - 1))
    for (left, a), (right, b) in zip(points, points[1:]):
        if fraction <= right:
            ratio = (fraction - left) / (right - left)
            return a + (b - a) * ratio
    raise ValueError("Invalid probe learning-rate schedule")


def same(a, b, field):
    if not identical(a, b):
        raise AssertionError(f"Nonfinite or nonidentical {field}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    p.add_argument("--steps", type=int, default=4)
    p.add_argument(
        "--single", action="store_true", help="Measurement only, no resume or export"
    )
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--chunk", type=int, choices=(0, 2, 4, 8, 16, 32, 64), default=4)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.steps <= 10000 or not 0 < a.tokens <= 262144 or a.tokens % 2048:
        p.error("Invalid step or token budget")
    if a.single and a.resume or not a.single and (a.tokens != 2048 or a.steps > 1000):
        p.error(
            "Paired audit requires one 2048-token sequence and at most 1000 updates"
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    if (
        "A800" not in torch.cuda.get_device_name()
        or torch.cuda.get_device_capability() != (8, 0)
    ):
        p.error("A800 SM80 required")
    tok = RustBPETokenizer.from_directory(a.tokenizer)
    plan = json.loads(a.plan.read_bytes())

    def batch(state=None):
        return make_loader(
            tok,
            1,
            2048,
            "train",
            device="cuda",
            data_dir=[str(a.data.resolve())],
            shuffle_seed=42,
            shuffle_buffer_size=4096,
            independent_documents=True,
            fim_rate=0.1,
            resume_state_dict=state,
        )

    def build(chunk):
        torch.manual_seed(42)
        model, stage = resolve(plan, tok.get_vocab_size())
        args = base_parser().parse_args(stage["args"])
        model.to_empty(device="cuda")
        model.init_weights()
        model.configure_attention_backend("cuda", "sdpa")
        for layer in model.transformer.h:
            layer.attn.full_sequence_backend = "torch"
        scale = base_batch_lr_scale(args.total_batch_size)
        ref = build_model_meta(
            args, 12, "mha", 32768, "bfloat16", aspect_ratio=args.aspect_ratio
        ).num_scaling_params()
        reference_tokens = (
            args.target_param_data_ratio
            if args.target_param_data_ratio > 0
            else BASE_DEFAULT_DATA_RATIO
        ) * (ref["transformer_matrices"] + ref["lm_head"])
        decay = (
            args.weight_decay
            * scale
            * reference_tokens
            / (args.total_batch_size * stage["steps"])
        )
        opt = model.setup_optimizer(
            matrix_lr=args.matrix_lr * scale,
            embedding_lr=args.embedding_lr * scale,
            scalar_lr=args.scalar_lr * scale,
            unembedding_lr=args.unembedding_lr * scale,
            weight_decay=decay,
            muon_ns_steps=args.muon_ns_steps,
        )
        opt.muon_update_chunk = chunk
        opt.set_gradient_policy(args.max_grad_norm)
        return model, opt, args, decay

    def schedule(arm, i):
        _, opt, args, decay = arm
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * probe_lr_multiplier(i, 131072)
            if group["kind"] == "muon":
                group["momentum"] = 0.85 + 0.12 * min(1, i / 400)
                group["weight_decay"] = (
                    decay * 0.5 * (1 + math.cos(math.pi * i / 131072))
                )

    def run(arm, data, i):
        m, opt, _, _ = arm
        schedule(arm, i)
        x, y, _, docs = data
        count = int(y.ne(-1).sum())
        if count == 0:
            raise ValueError("No valid targets")
        opt.zero_grad(set_to_none=True)
        logits = m(x, document_ids=docs)
        loss = (
            torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="sum"
            )
            / count
        )
        loss.backward()
        return (
            logits.detach(),
            loss.detach(),
            count,
            torch.cuda.get_rng_state(),
            torch.get_rng_state(),
        )

    if a.single:
        arm = build(a.chunk)
        model, opt, _, _ = arm
        loader = batch()
        for i in range(a.steps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            schedule(arm, i)
            opt.zero_grad(set_to_none=True)
            valid = torch.zeros((), device="cuda", dtype=torch.long)
            total = torch.zeros((), device="cuda", dtype=torch.float64)
            for _ in range(a.tokens // 2048):
                x, y, _, docs = next(loader)
                loss = model(x, y, loss_reduction="sum", document_ids=docs)
                (loss / a.tokens).backward()
                valid += y.ne(-1).sum()
                total += loss.detach().double()
            n = int(valid)
            if not n or not torch.isfinite(total):
                raise FloatingPointError("Invalid supervision or loss")
            if n != a.tokens:
                for v in model.parameters():
                    if v.grad is not None:
                        v.grad.mul_(a.tokens / n)
            start_opt, end_opt = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start_opt.record()
            opt.step()
            end_opt.record()
            end_opt.synchronize()
            seconds = time.perf_counter() - start
            print(
                json.dumps(
                    {
                        "step": i + 1,
                        "loss": total.item() / n,
                        "valid": n,
                        "seconds": seconds,
                        "input_tps": a.tokens / seconds,
                        "tps": n / seconds,
                        "optimizer_ms": start_opt.elapsed_time(end_opt),
                        "allocated": torch.cuda.max_memory_allocated(),
                        "reserved": torch.cuda.max_memory_reserved(),
                        "grad_norm": opt.last_step_stats["global_grad_norm"],
                    },
                    allow_nan=False,
                ),
                flush=True,
            )
        loader.close()
        return
    left, right = build(0), build(a.chunk)
    for x, y in zip(left[0].parameters(), right[0].parameters(), strict=True):
        same(x, y, "initial weights")
    loaders = [batch(), batch()]
    inputs = [next(loader) for loader in loaders]
    for i in range(a.steps):
        if i == a.steps // 2 and a.resume:
            # The loader state replays the pending, unconsumed batch.
            m, opt, _, _ = right
            with tempfile.TemporaryDirectory(dir=a.scratch) as tmp:
                path = Path(tmp) / "roundtrip.pt"
                torch.save(
                    {
                        "weights": m.state_dict(),
                        "optimizer": opt.state_dict(),
                        "chunk": a.chunk,
                        "pending": inputs[1][2],
                        "cpu": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state(),
                        "step": i,
                    },
                    path,
                )
                opt.zero_grad(set_to_none=True)
                del right, m, opt
                gc.collect()
                torch.cuda.empty_cache()
                loaders[1].close()
                saved = torch.load(
                    path, map_location="cpu", mmap=True, weights_only=True
                )
                if saved["step"] != i or saved["chunk"] != a.chunk:
                    raise ValueError("Checkpoint contract changed")
                right = build(a.chunk)
                right[0].load_state_dict(saved["weights"], strict=True)
                right[1].load_state_dict(saved["optimizer"], require_initialized=True)
                loaders[1] = batch(saved["pending"])
                inputs[1] = next(loaders[1])
                torch.set_rng_state(saved["cpu"])
                torch.cuda.set_rng_state(saved["cuda"])
                del saved
        for k in (0, 1, 3):
            same(inputs[0][k], inputs[1][k], f"input {k}")
        for key in ("cursor", "buffer", "epoch", "rg_idx", "pq_idx"):
            same(inputs[0][2][key], inputs[1][2][key], key)
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        first = run(left, inputs[0], i)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        second = run(right, inputs[1], i)
        same(first, second, "logits/loss/valid/RNG")
        for x, y in zip(left[0].parameters(), right[0].parameters(), strict=True):
            same(x.grad, y.grad, "gradient")
        left[1].step()
        right[1].step()
        same(left[1].last_step_stats, right[1].last_step_stats, "norm and clip")
        for x, y in zip(left[0].parameters(), right[0].parameters(), strict=True):
            same(x, y, "updated weights")
        same(
            left[1].state_dict(),
            right[1].state_dict(),
            "optimizer including LR and decay",
        )
        row = {
            "step": i + 1,
            "loss": first[1].item(),
            "valid": first[2],
            "stats": left[1].last_step_stats,
            "chunk": a.chunk,
            "restored": a.resume and i >= a.steps // 2,
            "data_sha256": tensor_digest(inputs[0][j] for j in (0, 1, 3)),
        }
        if i + 1 == a.steps:
            # Both arms are byte-compared above. Hash the common result once.
            row["weights_sha256"] = tensor_digest(left[0].parameters())
            row["optimizer_sha256"] = tensor_digest(
                t
                for state in left[1].state_dict()["state"].values()
                for t in state.values()
                if isinstance(t, torch.Tensor)
            )
        print(json.dumps(row, allow_nan=False), flush=True)
        del first, second
        for arm in (left, right):
            arm[1].zero_grad(set_to_none=True)
        del arm
        if i + 1 < a.steps:
            inputs = [next(loader) for loader in loaders]
    for loader in loaders:
        loader.close()


if __name__ == "__main__":
    main()
