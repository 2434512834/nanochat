"""Short offline training-update and KV benchmark, isolated from formal BASE runs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing, nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken
import torch

from chat.kv_cache import KVPagePool, PagedKVBatchView, PrefixKVCache
from chat.windowed_kv_cache import WindowedKVPagePool, WindowedPagedKVBatchView
from nanochat.data_loaders.dataloader import (
    async_prefetch_stats,
    maybe_async_prefetch,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.fingerprints import canonical_json_sha256
from nanochat.model.flash_attention import (
    attention_backend,
    can_use_fa2_for,
    explain_attention_backend,
    trace_attention_dispatch,
)
from nanochat.model.gpt import GPT
from nanochat.model.gpt_components import bf16_linear_autocast_step, enable_bf16_linear_autocast
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.gpt_optimizer import build_adamw_optimizer, build_muon_optimizer
from nanochat.runtime.checkpoint_manager import load_checkpoint, save_checkpoint
from nanochat.runtime.checkpoint_metadata import serialize_gpt_config
from nanochat.runtime.training_runtime import (
    compile_base_training_model,
    clip_grad_norm_and_check_,
    nonfinite_grad_flag,
    synchronize_training_step,
)
from nanochat.tokenizer.tokenizer import (
    SPLIT_PATTERN,
    TOKENIZER_ADDED_TOKENS,
    RustBPETokenizer,
)
from scripts.base.base_optimization_ab import _tensor_map_sha256
from tasks.eval_artifacts import atomic_write_json, file_sha256, validate_output_target

VARIANTS = {
    "A": {},
    "B": {"backend": "fa2"},
    "C": {"compile_mode": "default"},
    "D": {"compile_mode": "reduce-overhead"},
    "E": {"compile_mode": "max-autotune"},
    "F": {"fused_adamw": True},
    "G": {"bf16_linear": True},
    "H": {"loss_impl": "chunked"},
    "I": {"activation_checkpointing": "selective"},
    "J": {"qkv_fusion": True},
    "compile_no_graphs": {"compile_mode": "max-autotune-no-cudagraphs"},
    "liger": {"loss_impl": "liger_fused"},
    "gqa16": {"gqa_group_size": 1},
    "gqa8": {"gqa_group_size": 2},
    "gqa4": {"gqa_group_size": 4},
    "gqa2": {"gqa_group_size": 8},
    "full": {"local_pattern": "full"},
    "local1": {"local_pattern": "alternating_local_global"},
    "local5": {"local_pattern": "five_local_one_global"},
    "muon": {"optimizer": "muon"},
    "muon_compile": {"optimizer": "muon", "compile_optimizer": True},
    "prefetch_off": {"prefetch": False},
    "prefetch_1": {"prefetch_depth": 1},
    "prefetch_4": {"prefetch_depth": 4},
    "prefetch_8": {"prefetch_depth": 8},
    "copy_stream": {"copy_stream": True},
    "copy_stream_consumer": {"copy_stream": True, "training_timing_sync": "consumer"},
}
ARCHITECTURE = {"gqa16", "gqa8", "gqa4", "gqa2", "full", "local1", "local5"}
PREFETCH_CASES = {"prefetch_off", "prefetch_1", "prefetch_4", "prefetch_8"}
CPU_CASES = {"A", "H", "I", "J", "muon"} | PREFETCH_CASES | ARCHITECTURE
NUMERIC_CASES = set("ABCDEFGHIJ") | PREFETCH_CASES | {
    "copy_stream", "copy_stream_consumer", "compile_no_graphs", "liger", "muon", "muon_compile",
}
TARGET_GPUS = {
    "3090": ("RTX 3090", (8, 6)),
    "4090": ("RTX 4090", (8, 9)),
    "a800": ("A800", (8, 0)),
}
DEFAULT_CASES = (*"ABCDEFGHIJ", "gqa16", "gqa8", "gqa4", "gqa2", "full", "local1", "local5",
                 "muon", "prefetch_off")
SOURCE_FILES = (
    "chat/continuous_batching.py",
    "chat/kv_cache.py",
    "chat/windowed_kv_cache.py",
    "nanochat/data_loaders/dataloader.py",
    "nanochat/model/flash_attention.py",
    "nanochat/model/gpt.py",
    "nanochat/model/gpt_components.py",
    "nanochat/model/gpt_config.py",
    "nanochat/model/gpt_loss.py",
    "nanochat/model/gpt_optimizer.py",
    "nanochat/model/optim.py",
    "nanochat/runtime/training_profile.py",
    "nanochat/runtime/training_runtime.py",
    "scripts/base/base_train.py",
    "scripts/base/rtx3090_benchmark.py",
)


def build_parser(default_cases=DEFAULT_CASES):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-gpu", choices=TARGET_GPUS, default="3090")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true", help="functional checks only")
    parser.add_argument("--cases", nargs="+", choices=VARIANTS, default=default_cases)
    parser.add_argument(
        "--precision", nargs="+", choices=("fp16", "bf16"), default=["fp16", "bf16"]
    )
    parser.add_argument("--seed", type=int, default=3090)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--head-dim", type=int, default=32, help="query heads are derived as width // head_dim",
    )
    parser.add_argument("--gqa-group-size", type=int, default=1, help="query heads per KV head")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=900, help="seconds per isolated case")
    parser.add_argument("--local-window", type=int, default=128)
    parser.add_argument("--loss-chunk-size", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--grad-clip-norm", type=float, default=0)
    parser.add_argument("--checkpoint-probe", action="store_true", help="time an isolated checkpoint round trip")
    parser.add_argument(
        "--worker", nargs=3, metavar=("DIRECTORY", "PRECISION", "CASE"), help=argparse.SUPPRESS
    )
    return parser


def smi(*args):
    for executable in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        try:
            result = subprocess.run([executable, *args], capture_output=True, text=True, timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return result.stdout.strip()
    return None


def matches_target(target, name, capability, total_memory):
    model, expected_capability = TARGET_GPUS[target]
    if tuple(capability) != expected_capability:
        return False
    if target == "a800":
        return any(word == model for word in name.upper().replace("-", " ").split())
    return name.upper().endswith(model) and total_memory >= 23 * 2**30


def hardware(target="3090"):
    rows = smi("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    result = {
        "pytorch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "nvidia_smi": rows.splitlines() if rows else [],
        "cuda_device_count": torch.cuda.device_count(),
        "supported_precisions": {},
        "target_gpu": target,
    }
    if not result["cuda_available"]:
        result["blocker"] = "This PyTorch environment has no available CUDA device."
        return result
    props = torch.cuda.get_device_properties(0)
    result.update(
        device=props.name,
        capability=list(torch.cuda.get_device_capability(0)),
        total_memory_bytes=props.total_memory,
    )
    if result["cuda_device_count"] != 1 or not matches_target(
        target, props.name, result["capability"], props.total_memory,
    ):
        expected, capability = TARGET_GPUS[target]
        result["blocker"] = (
            f"The benchmark requires one visible {expected} CUDA device with capability "
            f"{capability[0]}.{capability[1]}."
        )
        return result
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        try:
            if name == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("native BF16 is unavailable")
            x = torch.ones((32, 32), dtype=dtype, device="cuda", requires_grad=True)
            (x @ x).float().mean().backward()
            supported = bool(torch.isfinite(x.grad).all().item())
            result["supported_precisions"][name] = {
                "supported": supported,
                "reason": None if supported else "non-finite matmul gradient",
            }
        except RuntimeError as exc:
            result["supported_precisions"][name] = {"supported": False, "reason": str(exc)}
    return result


def fixture(root, args):
    """Freeze two small synthetic Parquet splits independently of the dataset cache."""
    rng = random.Random(args.seed + 1)
    shards = {}
    for split in ("train", "val"):
        lines = [
            f"{split} example {i:04d}. "
            + "".join(rng.choices("abcdefghijklm nopqrstuvwxyz 0123456789.", k=37 + i % 137))
            for i in range(384)
        ]
        path = root / f"{split}.parquet"
        pq.write_table(pa.table({"text": lines}), path, row_group_size=64)
        shards[split] = {
            "text_sha256": canonical_json_sha256(lines),
            "file_sha256": file_sha256(path),
        }
    return shards


def loader(root, args, device, split, *, prefetch_depth=0, copy_stream=False):
    tokenizer = RustBPETokenizer(
        tiktoken.Encoding(
            name="offline_3090_fixture",
            pat_str=SPLIT_PATTERN,
            mergeable_ranks={bytes([value]): value for value in range(256)},
            special_tokens={token: 256 + i for i, token in enumerate(TOKENIZER_ADDED_TOKENS)},
        )
    )
    source = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer,
        args.batch_size,
        args.sequence_length,
        split,
        tokenizer_threads=1,
        device=device,
        buffer_size=64,
        data_dir=root,
        parquet_paths=(str(root / f"{split}.parquet"),),
        parquet_path_weights=(1,),
        data_order_seed=args.seed,
    )
    return maybe_async_prefetch(
        source, enabled=prefetch_depth > 0, max_prefetch=prefetch_depth,
        cuda_prefetch_device=device if copy_stream else None,
    )


def make_model(args, case, device, dtype):
    query_heads = args.width // args.head_dim
    group_size = VARIANTS[case].get("gqa_group_size", args.gqa_group_size)
    if query_heads % group_size:
        raise ValueError(f"{query_heads} query heads are not divisible by group size {group_size}")
    config = GPTConfig(
        sequence_len=args.sequence_length,
        vocab_size=args.vocab_size,
        n_layer=args.layers,
        n_embd=args.width,
        n_head=query_heads,
        n_kv_head=query_heads,
    ).validate()
    torch.manual_seed(args.seed)
    reference = GPT(config)
    reference.init_weights(embedding_dtype=torch.float32)
    state = reference.state_dict()
    source_hash = _tensor_map_sha256(state)
    del reference
    options = VARIANTS[case]
    kv_heads = query_heads // group_size
    pattern = options.get("local_pattern", "full")
    if kv_heads != config.n_head:
        for key, weight in state.items():
            if key.endswith((".c_k.weight", ".c_v.weight")):
                state[key] = (
                    weight.reshape(kv_heads, config.n_head // kv_heads, -1, config.n_embd)
                    .mean(dim=1)
                    .flatten(0, 1)
                )
    if options.get("qkv_fusion"):
        for i in range(config.n_layer):
            prefix = f"transformer.h.{i}.attn."
            state[prefix + "c_qkv.weight"] = torch.cat(
                [state.pop(prefix + f"c_{part}.weight") for part in ("q", "k", "v")]
            )
    layered_pattern = pattern == "alternating_local_global"
    model = GPT(
        replace(
            config,
            n_kv_head=kv_heads,
            qkv_fusion=options.get("qkv_fusion", False),
            activation_checkpointing_mode=options.get("activation_checkpointing", "none"),
            activation_checkpointing_interval=2 if case == "I" else 1,
            attention_pattern=pattern if layered_pattern else "full",
            local_attention_window=args.local_window if layered_pattern else 0,
        )
    )
    model.load_state_dict(state, strict=True)
    if pattern == "five_local_one_global":
        # A benchmark-only layer schedule. It does not change checkpoint/config semantics.
        for block in model.transformer.h:
            if block.layer_idx % 6 != 5:
                block.attn.window_size = (args.local_window, 0)
    model.compute_dtype = dtype
    model.to(device)
    model.prepare_context(args.sequence_length)
    if options.get("bf16_linear"):
        enable_bf16_linear_autocast(model, loss_impl="full")
    return model, source_hash, _tensor_map_sha256(state)


class Utilization:
    """Low-frequency NVML-backed samples for the actual CUDA UUID."""

    def __init__(self, uuid):
        self.uuid = uuid
        self.values = []
        self.power_watts = []
        self.memory_used_mib = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.done.is_set():
            value = smi(
                "-i", self.uuid, "--query-gpu=utilization.gpu,power.draw,memory.used",
                "--format=csv,noheader,nounits",
            )
            if value is not None:
                for raw, samples in zip(
                    value.split(","), (self.values, self.power_watts, self.memory_used_mib),
                    strict=False,
                ):
                    try:
                        sample = float(raw)
                    except ValueError:
                        continue
                    if math.isfinite(sample):
                        samples.append(sample)
            if self.done.wait(0.2):
                break

    def __enter__(self):
        if self.uuid.startswith("GPU-"):
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        if self.thread.is_alive():
            self.thread.join()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_step(model, compiled, optimizer, scaler, data, args, options, device, *, samples=None):
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    events = []
    durations = dict(loader_host=0.0, forward=0.0, backward=0.0, optimizer=0.0)

    def measure(name, operation, *operation_args, **operation_kwargs):
        start = time.perf_counter()
        if device.type == "cuda" and name != "loader_host":
            event_start, event_end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            event_start.record()
            result = operation(*operation_args, **operation_kwargs)
            event_end.record()
            events.append((name, event_start, event_end))
        else:
            result = operation(*operation_args, **operation_kwargs)
            durations[name] += (time.perf_counter() - start) * 1000
        return result

    loss_sum = torch.zeros((), device=device)
    valid = torch.zeros((), device=device, dtype=torch.long)
    nominal_tokens = args.batch_size * args.sequence_length * args.accumulation
    with bf16_linear_autocast_step(device.type) if options.get("bf16_linear") else nullcontext():
        for _ in range(args.accumulation):
            if device.type == "cuda" and options.get("compile_mode") in {"reduce-overhead", "max-autotune"}:
                torch.compiler.cudagraph_mark_step_begin()
            ids, targets, _ = measure("loader_host", next, data)
            if samples is not None:
                samples.append({"x": ids.detach().clone(), "y": targets.detach().clone()})
            loss = measure(
                "forward",
                compiled,
                ids,
                targets,
                loss_reduction="sum",
                loss_impl=options.get("loss_impl", "full"),
                loss_chunk_size=args.loss_chunk_size,
            )
            loss_sum += loss.detach()
            valid += (targets != -1).sum()
            measure("backward", scaler.scale(loss / nominal_tokens).backward)

    def update():
        scaler.unscale_(optimizer)
        count = int(valid.item())
        if not count:
            raise RuntimeError("fixture produced an empty supervision window")
        gradients = [p.grad for p in model.parameters()]
        if any(gradient is None for gradient in gradients):
            raise RuntimeError("missing model gradient")
        torch._foreach_mul_(gradients, nominal_tokens / count)
        if args.grad_clip_norm > 0:
            _, bad_gradient = clip_grad_norm_and_check_(model.parameters(), args.grad_clip_norm)
        else:
            bad_gradient = nonfinite_grad_flag(model.parameters(), device=device)
        if bool(bad_gradient | ~loss_sum.isfinite()):
            raise FloatingPointError("non-finite loss or gradient before optimizer update")
        scaler.step(optimizer)
        scaler.update()

    measure("optimizer", update)
    synchronize_training_step(device, scope=options.get("training_timing_sync", "device"))
    wall = time.perf_counter() - started
    for name, start, end in events:
        durations[name] += start.elapsed_time(end)
    return {
        "wall_seconds": wall,
        "phase_ms": durations,
        "valid_tokens": int(valid.item()),
        "loss": float((loss_sum / valid).item()),
    }


def canonical_tensors(model, kind):
    named = {}
    for name, p in model.named_parameters():
        value = (p.grad if kind == "gradient" else p).detach().float().cpu().clone()
        if name.endswith(".c_qkv.weight"):
            config = model.config
            kv_rows = config.n_kv_head * (config.n_embd // config.n_head)
            parts = value.split((config.n_embd, kv_rows, kv_rows))
            for part, tensor in zip(("q", "k", "v"), parts, strict=True):
                named[name.replace("c_qkv", f"c_{part}")] = tensor
        else:
            named[name] = value
    return named


def comparison(expected, actual, atol, rtol):
    """Check every tensor element and record the worst tensor-level error."""
    ratio, maximum, worst = 0.0, 0.0, None
    largest_difference = None
    allclose = True
    if set(expected) != set(actual):
        raise ValueError("comparison tensor names differ")
    for name, ref in expected.items():
        value = actual[name]
        if ref.shape != value.shape:
            raise ValueError(f"comparison tensor shape differs for {name}")
        delta = (value - ref).abs()
        allclose &= torch.allclose(value, ref, atol=atol, rtol=rtol)
        absolute_error = float(delta.max())
        if absolute_error > maximum:
            maximum = absolute_error
            index = int(delta.reshape(-1).argmax())
            largest_difference = {
                "tensor": name, "flat_index": index,
                "reference": float(ref.reshape(-1)[index]),
                "candidate": float(value.reshape(-1)[index]),
            }
        relative = float(delta.norm() / (atol * math.sqrt(delta.numel()) + rtol * ref.norm()))
        if not math.isfinite(relative):
            raise FloatingPointError(f"non-finite comparison for {name}")
        if relative > ratio:
            ratio, worst = relative, name
    return {
        "passed": allclose and ratio <= 1.0,
        "max_abs": maximum,
        "worst_tensor": worst,
        "largest_component_difference": largest_difference,
        "max_error_to_tolerance": ratio,
        "atol": atol,
        "rtol": rtol,
    }


def compare_first_adamw_step(initial, gradients, weight_delta, *, lr, eps, weight_decay):
    """Check FP32 master updates against the AdamW first-step formula."""
    expected = {}
    for name, weight in initial.items():
        # Both bias corrections cancel their respective beta factors at step 1.
        # Compute in FP64, then round once to the master weight's dtype.
        grad = gradients[name].double()
        updated = weight.double() * (1.0 - lr * weight_decay)
        updated -= lr * grad / (grad.abs() + eps)
        expected[name] = updated.to(dtype=weight.dtype) - weight
    return comparison(expected, weight_delta, atol=2e-7, rtol=2e-5)


@torch.inference_mode()
def validation_and_kv(model, root, args, case, device):
    model.eval()
    with closing(loader(root, args, device, "val")) as batches:
        losses, counts = [], []
        for _ in range(2):
            ids, targets, _ = next(batches)
            losses.append(float(model(ids, targets, loss_reduction="sum").item()))
            counts.append(int((targets != -1).sum().item()))
        result = {"validation_loss": sum(losses) / sum(counts), "valid_tokens": sum(counts)}
        if case in ARCHITECTURE:
            result["kv"] = kv_probe(model, ids[:1], args, device)
        if case in {"local1", "local5"}:
            result["windowed_kv"] = kv_probe(model, ids[:1], args, device, windowed=True)
    return result


def kv_probe(model, ids, args, device, *, windowed=False):
    length = ids.size(1)
    decode_steps = min(8, length // 4)
    prefill = length - decode_steps
    config = model.config
    window_rows = [
        block.layer_idx for block in model.transformer.h if block.attn.window_size[0] >= 0
    ]
    num_pages = math.ceil(length / args.page_size) + 1
    prefill_chunk = min(prefill, args.page_size)
    with attention_backend("sdpa"):
        expected = model(ids)
        pool_options = {
            "num_pages": num_pages, "page_size": args.page_size,
            "device": device, "dtype": model.compute_dtype,
        }
        if windowed:
            # Allow a partial leading page and a whole incoming chunk before
            # reclaiming pages when the append commits.
            local_capacity = args.local_window + args.page_size - 1 + prefill_chunk
            local_pages = min(num_pages, math.ceil(local_capacity / args.page_size))
            pool = WindowedKVPagePool(model, local_num_pages=local_pages, **pool_options)
            view_class = WindowedPagedKVBatchView
            physical_pools = pool.full_pool, pool.local_pool
        else:
            pool = KVPagePool(
                num_layers=config.n_layer, num_kv_heads=config.n_kv_head,
                head_dim=config.n_embd // config.n_head, **pool_options,
            )
            view_class = PagedKVBatchView
            physical_pools = (pool,)
        allocations = []
        with pool.new_request() as handle, PrefixKVCache(pool, max_entries=1) as prefix:
            view = view_class([handle])

            def append(chunk):
                view.prepare_append(chunk.size(1))
                allocations.append(tuple(item.allocated_pages for item in physical_pools))
                return model(chunk, kv_cache=view)

            sync(device)
            started = time.perf_counter()
            prefill_output = [append(chunk) for chunk in ids[:, :prefill].split(prefill_chunk, dim=1)]
            sync(device)
            prefill_s = time.perf_counter() - started
            actual = torch.cat(prefill_output, dim=1)
            pages = [pool.allocated_pages]
            full_handle = handle.full if windowed else handle
            initial_page = full_handle.page_ids[0]
            outputs = []
            sync(device)
            started = time.perf_counter()
            for pos in range(prefill, length):
                outputs.append(append(ids[:, pos : pos + 1]))
                pages.append(pool.allocated_pages)
            sync(device)
            decode_s = time.perf_counter() - started
            decoded = torch.cat(outputs, dim=1)
            old_page_retained = initial_page in full_handle.page_ids
            local_retained_tokens = handle.local.length if windowed else None
            # Independently exercise LRU eviction with no request owner remaining.
            prefix.store(ids[0].tolist(), handle)
            handle.close()
            before_eviction = pool.allocated_pages
            evicted = len(prefix.evict_lru(1))
            after_eviction = pool.allocated_pages
        temporary = pool.new_request()
        with temporary:
            view_class([temporary]).prepare_append(1)
            pages_during_reservation = pool.allocated_pages
        pages_after_close = pool.allocated_pages
        atol = 2e-5 if device.type == "cpu" else 2e-2
        prefill_parity = comparison(
            {"logits": expected[:, :prefill].float()}, {"logits": actual.float()}, atol, atol
        )
        decode_parity = comparison(
            {"logits": expected[:, prefill:].float()}, {"logits": decoded.float()}, atol, atol
        )
        return {
            "backend": "paged_sdpa",
            "prefill_tokens": prefill,
            "prefill_chunk_size": prefill_chunk,
            "decode_tokens": decode_steps,
            "prefill_seconds": prefill_s,
            "decode_seconds": decode_s,
            "prefill_tokens_per_second": prefill / prefill_s,
            "decode_tokens_per_second": decode_steps / decode_s,
            "prefill_parity": prefill_parity,
            "decode_parity": decode_parity,
            "local_layers": window_rows,
            "window": args.local_window if window_rows else None,
            "window_crossed": bool(window_rows) and length > args.local_window + args.page_size,
            "leading_page_retained": old_page_retained,
            "active_pages": pages,
            "reserved_bytes": pool.storage_nbytes,
            "peak_active_bytes": max(
                sum(item.storage_nbytes * count // item.num_pages for item, count in
                    zip(physical_pools, active, strict=True))
                for active in allocations
            ),
            "local_retained_tokens": local_retained_tokens,
            "local_capacity_pages": pool.local_pool.num_pages if windowed else None,
            "local_peak_pages": max(active[1] for active in allocations) if windowed else None,
            "local_pages_after_close": pool.local_pool.allocated_pages if windowed else None,
            "prefix_pages_before_eviction": before_eviction,
            "prefix_entries_evicted": evicted,
            "prefix_pages_after_eviction": after_eviction,
            "pages_during_reservation": pages_during_reservation,
            "pages_after_close": pages_after_close,
        }


def operator_probe(model, step_model, root, args, options, device):
    """Profile a separate forward/backward to identify SDPA and large operators."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    model.train()
    model.zero_grad(set_to_none=True)
    with closing(loader(root, args, device, "val")) as data:
        ids, targets, _ = next(data)
        sync(device)
        with torch.profiler.profile(activities=activities, record_shapes=True) as profile:
            step_model(
                ids,
                targets,
                loss_impl=options.get("loss_impl", "full"),
                loss_chunk_size=args.loss_chunk_size,
            ).backward()
            sync(device)
    events = profile.key_averages(group_by_input_shape=True)
    largest = sorted(
        events,
        key=lambda event: (
            event.self_device_time_total if device.type == "cuda" else event.self_cpu_time_total
        ),
        reverse=True,
    )[:20]
    return {
        "scope": "untimed single microbatch forward/backward after measured updates",
        "attention_operators": sorted(
            {
                event.key
                for event in events
                if any(
                    name in event.key.lower()
                    for name in ("scaled_dot_product", "flash_attn", "flashattention")
                )
            }
        ),
        "top_self_time": [
            {
                "operator": event.key,
                "count": event.count,
                "input_shapes": event.input_shapes,
                "self_cpu_us": event.self_cpu_time_total,
                "self_device_us": event.self_device_time_total,
            }
            for event in largest
        ],
    }


def cuda_memory(device):
    if device.type != "cuda":
        return None
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def checkpoint_probe(root, model, optimizer, step):
    with tempfile.TemporaryDirectory(prefix="checkpoint-", dir=root) as path:
        started = time.perf_counter()
        save_checkpoint(
            path, step, model.state_dict(), optimizer.state_dict(), {
                "step": step, "model_config": serialize_gpt_config(model.config),
                "parent_checkpoint": None, "conversion_method": "fresh_init",
            },
        )
        save_seconds = time.perf_counter() - started
        started = time.perf_counter()
        weights, optimizer_state, _ = load_checkpoint(path, step, "cpu", load_optimizer=True)
        load_seconds = time.perf_counter() - started
        if weights.keys() != model.state_dict().keys() or not optimizer_state["state"]:
            raise RuntimeError("checkpoint probe did not restore model and optimizer tensors")
        return {"save_seconds": save_seconds, "load_seconds": load_seconds,
                "bytes": sum(p.stat().st_size for p in Path(path).iterdir() if p.is_file())}


def run_case(root, args, precision, case):
    torch.set_num_threads(1)
    device = torch.device("cpu" if precision == "fp32" else "cuda:0")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    config = VARIANTS[case]
    backend = config.get("backend", "sdpa")
    compile_optimizer = config.get("compile_optimizer", False)
    if case == "liger" and importlib.util.find_spec("liger_kernel") is None:
        return {"status": "unsupported", "reason": "liger-kernel is not installed"}
    model, source_hash, state_hash = make_model(args, case, device, dtype)
    if backend == "fa2" and not can_use_fa2_for(
        device=device,
        dtype=dtype,
        head_dim=args.width // model.config.n_head,
    ):
        _, reason = explain_attention_backend(
            device=device, dtype=dtype, head_dim=args.width // model.config.n_head
        )
        return {"status": "unsupported", "reason": reason}
    optimizer = (
        build_muon_optimizer(model, compile_optimizer=compile_optimizer)
        if config.get("optimizer") == "muon"
        else build_adamw_optimizer(
            model, lr=3e-4, fused="on" if config.get("fused_adamw") else "off"
        )
    )
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    mode = config.get("compile_mode")
    compiled = compile_base_training_model(model, mode=mode, device=device) if mode else model
    uuid = (
        str(getattr(torch.cuda.get_device_properties(device), "uuid", ""))
        if device.type == "cuda"
        else ""
    )
    settings = args.accumulation * args.batch_size * args.sequence_length
    init = canonical_tensors(model, "weight") if case in NUMERIC_CASES else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with (
        attention_backend(backend),
        closing(loader(
            root, args, device, "train",
            prefetch_depth=config.get("prefetch_depth", 2) if config.get("prefetch", True) else 0,
            copy_stream=config.get("copy_stream", False),
        )) as data,
    ):
        samples = []
        first = train_step(
            model, compiled, optimizer, scaler, data, args, config, device, samples=samples
        )
        cold_compile_metrics = (
            {
                name: list(samples)
                for name, samples in torch._dynamo.utils.compilation_time_metrics.items()
            }
            if mode or compile_optimizer
            else None
        )
        batch_hash = canonical_json_sha256([_tensor_map_sha256(batch) for batch in samples])
        proof = None
        if init is not None:
            weights = canonical_tensors(model, "weight")
            proof = {
                "loss": first["loss"],
                "gradient": canonical_tensors(model, "gradient"),
                "weight_delta": {name: weight - init[name] for name, weight in weights.items()},
                "initial_sha256": _tensor_map_sha256(init),
                "batch_sha256": batch_hash,
            }
            if isinstance(optimizer, torch.optim.AdamW):
                (group,) = optimizer.param_groups
                proof["adamw_first_step"] = compare_first_adamw_step(
                    init, proof["gradient"], proof["weight_delta"],
                    lr=group["lr"], eps=group["eps"], weight_decay=group["weight_decay"],
                )
            del weights
        del init, samples
        for _ in range(args.warmup):
            train_step(model, compiled, optimizer, scaler, data, args, config, device)
        warmup_memory = cuda_memory(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        cpu_started = time.process_time()
        stable_started = time.perf_counter()
        with Utilization(uuid) as utilization:
            measured = [
                train_step(model, compiled, optimizer, scaler, data, args, config, device)
                for _ in range(args.steps)
            ]
            cpu_elapsed = time.process_time() - cpu_started
            wall_elapsed = time.perf_counter() - stable_started
        steady_memory = cuda_memory(device)
        prefetch = async_prefetch_stats(data)
        with (
            torch.no_grad(),
            trace_attention_dispatch() as routes,
            closing(
                loader(
                    root,
                    args,
                    device,
                    "val",
                )
            ) as probe,
        ):
            ids, _, _ = next(probe)
            model(ids, logits_to_keep=1)
        validation = validation_and_kv(model, root, args, case, device)
        validation["operator_probe"] = (
            operator_probe(model, compiled, root, args, config, device)
            if case in {"A", "B"}
            else None
        )
    parity = None
    if proof is not None:
        reference = reference_case(case)
        reference_path = root / f"reference-{precision}-{reference}.pt"
        if case == reference:
            torch.save(proof, reference_path)
        else:
            ref = torch.load(reference_path, map_location="cpu", weights_only=True)
            atol, rtol = {"fp32": (2e-7, 2e-5), "fp16": (3e-6, 0.008), "bf16": (1e-5, 0.02)}[
                precision
            ]
            parity = {
                "initial_and_batch_match": all(
                    ref[key] == proof[key]
                    for key in (
                        "initial_sha256",
                        "batch_sha256",
                    )
                ),
                "loss_absolute_error": abs(ref["loss"] - proof["loss"]),
                "loss_passed": math.isclose(
                    ref["loss"], proof["loss"], rel_tol=rtol / 10, abs_tol=atol
                ),
                "gradient": comparison(ref["gradient"], proof["gradient"], atol, rtol),
                "weight_delta": comparison(ref["weight_delta"], proof["weight_delta"], atol, rtol),
            }
            component = parity["weight_delta"]["largest_component_difference"]
            if component is not None:
                name, index = component["tensor"], component["flat_index"]
                component["reference_gradient"] = float(ref["gradient"][name].reshape(-1)[index])
                component["candidate_gradient"] = float(proof["gradient"][name].reshape(-1)[index])
    elapsed = sum(step["wall_seconds"] for step in measured)
    step_times_ms = [1000 * step["wall_seconds"] for step in measured]
    checkpoint = (
        checkpoint_probe(root, model, optimizer, 1 + args.warmup + args.steps)
        if args.checkpoint_probe and case != "local5" else None
    )
    return {
        "status": "measured",
        "device": str(device),
        "model_config": asdict(model.config),
        "options": config,
        "initial_source_sha256": source_hash,
        "initial_layout_sha256": state_hash,
        "first_update_batch_sha256": batch_hash,
        "adamw_first_step": None if proof is None else proof.get("adamw_first_step"),
        "parity": parity,
        "first_update_wall_seconds": first["wall_seconds"],
        "cold_compile_inclusive_seconds": first["wall_seconds"] if mode or compile_optimizer else None,
        "cold_compile_timers_seconds": cold_compile_metrics,
        "dynamo_counters": (
            {
                name: {str(key): value for key, value in values.items()}
                for name, values in torch._dynamo.utils.counters.items()
            }
            if mode or compile_optimizer
            else None
        ),
        "warmup_updates_after_first": args.warmup,
        "stable_seconds": elapsed,
        "tokens_per_second": settings * args.steps / elapsed,
        "valid_tokens_per_second": sum(s["valid_tokens"] for s in measured) / elapsed,
        "mean_step_ms": statistics.fmean(step_times_ms),
        "median_step_ms": statistics.median(step_times_ms),
        "p95_step_ms": sorted(step_times_ms)[math.ceil(0.95 * len(step_times_ms)) - 1],
        "warmup_excluded_steps": measured,
        "cuda_memory": steady_memory,
        "cuda_memory_during_first_update_and_warmup": warmup_memory,
        "prefetch": prefetch,
        "gpu_utilization_percent": statistics.fmean(utilization.values)
        if utilization.values
        else None,
        "gpu_utilization_samples": utilization.values,
        "gpu_power_watts_samples": utilization.power_watts,
        "gpu_used_mib_samples": utilization.memory_used_mib,
        "cpu_process_percent_of_one_core": 100 * cpu_elapsed / wall_elapsed,
        "checkpoint_probe": checkpoint,
        "attention_backend_policy": backend,
        "eager_attention_dispatch_probe": sorted(routes),
        **validation,
    }


def evaluate_group(group):
    gate_failed = group["A"]["status"] != "measured"
    for case, result in group.items():
        if result["status"] != "measured":
            gate_failed |= result["status"] in {"failed", "timeout", "blocked"}
            continue
        first_step = result.get("adamw_first_step")
        first_step_passed = first_step is None or first_step["passed"]
        gate_failed |= not first_step_passed
        comparison_case = reference_case(case)
        reference = group.get(comparison_case, {})
        if reference.get("status") == "measured" and case != comparison_case:
            common_inputs = all(reference[key] == result[key] for key in (
                "initial_source_sha256", "first_update_batch_sha256",
            ))
            result["relative_to"] = {
                "case": comparison_case,
                "initial_source_and_first_batch_match": common_inputs,
                "tokens_per_second_change_fraction": (
                    result["tokens_per_second"] / reference["tokens_per_second"] - 1
                ),
                "validation_loss_change": result["validation_loss"] - reference["validation_loss"],
            }
            gate_failed |= not common_inputs
        parity = result.get("parity")
        if parity is not None:
            result["numeric_gate_passed"] = all(
                (
                    first_step_passed,
                    parity["initial_and_batch_match"],
                    parity["loss_passed"],
                    parity["gradient"]["passed"],
                    parity["weight_delta"]["passed"],
                )
            )
            gate_failed |= not result["numeric_gate_passed"]
        kv = result.get("kv")
        if kv is not None:
            result["kv_gate_passed"] = kv_gate_passed(kv)
            gate_failed |= not result["kv_gate_passed"]
        windowed = result.get("windowed_kv")
        if windowed is not None:
            result["windowed_kv_gate_passed"] = (
                kv_gate_passed(windowed) and windowed["local_pages_after_close"] == 0
                and (not windowed["window_crossed"] or
                     windowed["local_retained_tokens"] <
                     windowed["prefill_tokens"] + windowed["decode_tokens"])
            )
            gate_failed |= not result["windowed_kv_gate_passed"]
    return gate_failed


def kv_gate_passed(kv):
    return (
        kv["prefill_parity"]["passed"] and kv["decode_parity"]["passed"]
        and kv["prefix_entries_evicted"] == kv["pages_during_reservation"] == 1
        and kv["prefix_pages_after_eviction"] == kv["pages_after_close"] == 0
    )


def reference_case(case):
    if case == "copy_stream_consumer":
        return "copy_stream"
    if case in {"muon", "muon_compile"}:
        return "muon"
    if case.startswith("gqa"):
        return "gqa16"
    if case in ARCHITECTURE:
        return "full"
    return "A"


def main(argv=None, *, default_cases=DEFAULT_CASES):
    parser = build_parser(default_cases)
    args = parser.parse_args(argv)
    if args.worker:
        directory, precision, case = args.worker
        atomic_write_json(args.output, run_case(Path(directory), args, precision, case))
        return 0
    args.output = validate_output_target(args.output)
    if args.output.suffix != ".json":
        parser.error("--output must be a new .json report")
    if any(
        getattr(args, field) < 1
        for field in (
            "batch_size",
            "accumulation",
            "layers",
            "steps",
            "timeout",
            "loss_chunk_size",
            "page_size",
            "gqa_group_size",
        )
    ) or not (
        8 <= args.sequence_length
        and args.seed >= 0
        and args.vocab_size >= 256 + len(TOKENIZER_ADDED_TOKENS)
        and args.warmup >= 0
        and 0 < args.local_window < args.sequence_length
        and math.isfinite(args.grad_clip_norm) and args.grad_clip_norm >= 0
    ):
        parser.error("invalid benchmark dimensions, vocabulary, seed, or step count")
    if not (2 <= args.head_dim <= 256 and args.head_dim % 2 == 0
            and args.width >= args.head_dim and args.width % args.head_dim == 0):
        parser.error("--width must be a positive multiple of an even --head-dim in [2, 256]")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("run with one process, outside torchrun")
    query_heads = args.width // args.head_dim
    if query_heads % args.gqa_group_size:
        parser.error("--gqa-group-size must divide the query-head count")
    probe = hardware(args.target_gpu)
    precisions = ["fp32"] if args.cpu_smoke else list(dict.fromkeys(args.precision))
    cases = list(dict.fromkeys(
        item for case in ("A", *args.cases) for item in (reference_case(case), case)
    ))
    source_root = Path(__file__).resolve().parents[2]
    report = {
        "schema": "nanochat.cuda_training_benchmark.v2",
        "hardware": probe,
        "benchmark_source_sha256": file_sha256(Path(__file__)),
        "source_files_sha256": {path: file_sha256(source_root / path) for path in SOURCE_FILES},
        "query_heads": query_heads,
        "scope": "cpu_functional_only" if args.cpu_smoke else "synthetic_training_update",
        "status": "probe_only" if args.probe_only else "running",
        "protocol": {
            key: value for key, value in vars(args).items() if key not in {"output", "worker"}
        },
        "results": {p: {} for p in precisions},
        "source_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_root,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
    }
    if args.probe_only or (probe.get("blocker") and not args.cpu_smoke):
        report["status"] = "blocked" if probe.get("blocker") else "probe_only"
        for precision in precisions:
            report["results"][precision] = {
                case: {"status": report["status"], "reason": probe.get("blocker")} for case in cases
            }
        atomic_write_json(args.output, report, pretty=True)
        return 0 if args.probe_only else 2
    atomic_write_json(args.output, report, pretty=True)
    with tempfile.TemporaryDirectory(prefix="nanochat-bench-") as work:
        root = Path(work)
        report["fixture"] = fixture(root, args)
        for precision in precisions:
            for case in cases:
                print(f"{precision} {case}", flush=True)
                group_size = VARIANTS[case].get("gqa_group_size", args.gqa_group_size)
                reference = reference_case(case)
                min_layers = {"local1": 2, "local5": 6}.get(case, 1)
                if query_heads % group_size:
                    result = {
                        "status": "unsupported",
                        "reason": f"{query_heads} query heads are not divisible by group size {group_size}",
                    }
                elif args.layers < min_layers:
                    result = {
                        "status": "unsupported",
                        "reason": f"the {case} schedule requires at least {min_layers} layers",
                    }
                elif args.cpu_smoke and case not in CPU_CASES:
                    result = {"status": "unsupported", "reason": "requires target CUDA environment"}
                elif case == "G" and precision != "bf16":
                    result = {"status": "unsupported", "reason": "only applicable to BF16"}
                elif (
                    not args.cpu_smoke and not probe["supported_precisions"][precision]["supported"]
                ):
                    result = {
                        "status": "unsupported",
                        "reason": probe["supported_precisions"][precision]["reason"],
                    }
                elif (
                    case in NUMERIC_CASES and case != reference
                    and report["results"][precision][reference]["status"] != "measured"
                ):
                    result = {"status": "blocked", "reason": "eager parity reference failed"}
                else:
                    artifact = root / f"{precision}-{case}.json"
                    command = [
                        sys.executable,
                        "-m",
                        "scripts.base.rtx3090_benchmark",
                        "--output",
                        str(artifact),
                        "--worker",
                        str(root),
                        precision,
                        case,
                    ]
                    for key in (
                        "seed",
                        "batch_size",
                        "sequence_length",
                        "accumulation",
                        "layers",
                        "width",
                        "head_dim",
                        "gqa_group_size",
                        "vocab_size",
                        "warmup",
                        "steps",
                        "local_window",
                        "loss_chunk_size",
                        "page_size",
                        "grad_clip_norm",
                    ):
                        command.extend(("--" + key.replace("_", "-"), str(getattr(args, key))))
                    if args.checkpoint_probe:
                        command.append("--checkpoint-probe")
                    try:
                        completed = subprocess.run(
                            command,
                            capture_output=True,
                            text=True,
                            timeout=args.timeout,
                            env={
                                **os.environ,
                                "TRITON_CACHE_DIR": str(root / f"triton-{precision}-{case}"),
                                "TORCHINDUCTOR_CACHE_DIR": str(
                                    root / f"inductor-{precision}-{case}"
                                ),
                            },
                        )
                        result = (
                            json.loads(artifact.read_text(encoding="utf-8"))
                            if completed.returncode == 0
                            else {
                                "status": "failed",
                                "exit_code": completed.returncode,
                                "stderr": completed.stderr[-5000:],
                            }
                        )
                    except subprocess.TimeoutExpired:
                        result = {"status": "timeout", "seconds": args.timeout}
                report["results"][precision][case] = result
                atomic_write_json(args.output, report, pretty=True, overwrite=True)
    gate_failures = [
        precision for precision, group in report["results"].items() if evaluate_group(group)
    ]
    report["status"] = "completed_with_gate_failures" if gate_failures else "completed"
    report["gate_failure_precisions"] = gate_failures
    atomic_write_json(args.output, report, pretty=True, overwrite=True)
    return int(bool(gate_failures))


if __name__ == "__main__":
    sys.exit(main())
