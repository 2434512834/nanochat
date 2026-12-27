"""Offline BF16 KDA/MHA training trials. Run one configuration per process."""

import argparse
from contextlib import contextmanager, nullcontext
from functools import wraps
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import resource
import statistics
import subprocess
import time
from types import MethodType, SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.attention.dense import CausalSelfAttention
from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.hybrids import KimiDeltaAttention
from nanochat.checkpoint_manager import tokenizer_sha256
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import loss, projection, rmsnorm
from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_config import base_batch_lr_scale
from scripts.bench_full_sequence import assert_finite_close, compare_gradients, gradient


SDPA = dict(math=SDPBackend.MATH, flash=SDPBackend.FLASH_ATTENTION,
            efficient=SDPBackend.EFFICIENT_ATTENTION, cudnn=SDPBackend.CUDNN_ATTENTION)
DENSE = ("math", "auto", "flash", "efficient", "cudnn", "fa2-torch", "fa2", "fa3",
         "chunked", "merged-graph")
RECURRENT = ("scan", "chunk", "torch", "fla")


def projected_qkv(attention, x):
    projections = attention.c_q, attention.c_k, attention.c_v
    weights = torch.cat([layer.weight.to(x.dtype) for layer in projections])
    return torch.nn.functional.linear(x, weights).split([layer.out_features for layer in projections], dim=-1)


def build(args, length, reference=False):
    torch.manual_seed(args.seed)
    variant = None if args.arch == "mha" else args.arch
    config = GPTConfig(sequence_len=length, vocab_size=13000, n_embd=512, n_head=8, n_kv_head=8,
                       n_layer=8 if variant == "kda+mha" else 6, attention_variant=variant,
                       ffn_activation="swiglu", ffn_hidden_dim=args.ffn,
                       embedding_precision="C", compute_dtype="bfloat16")
    model = GPT(config).cuda()
    model.init_weights()
    model.loss_chunk_size = args.loss_chunk_size
    baseline = args.reference_backend or ("math" if variant in (None, "kda+mha") else "scan")
    backend = baseline if reference else args.backend
    model.configure_attention_backend("cuda", backend if backend in ("fa2", "fa3", "fa2-torch")
                                      else "fa2" if backend in ("chunked", "merged-graph") else "sdpa")
    layers = model.transformer.h
    counts = {cls.__name__: sum(type(block.attn) is cls for block in layers)
              for cls in (CausalSelfAttention, KimiDeltaAttention, GatedDeltaNet)}
    assert (config.n_embd, config.n_head, config.n_kv_head, config.n_layer) == (
        512, 8, 8, 8 if variant == "kda+mha" else 6)
    assert counts == dict(CausalSelfAttention=6 if variant is None else 2 if variant == "kda+mha" else 0,
                          KimiDeltaAttention=6 if variant in ("kda", "kda+mha") else 0,
                          GatedDeltaNet=6 if variant == "gdn" else 0)
    for block in layers:
        attn = block.attn
        if not reference and args.unfused_swiglu:
            block.mlp.fused_swiglu = False
        if type(attn) is CausalSelfAttention:
            if backend in ("chunked", "merged-graph"):
                attn.fa2_mode, attn.fa2_chunk_size = backend, args.chunk_size
            if args.fuse_qkv and not reference:
                attn._project_qkv = MethodType(projected_qkv, attn)
        if isinstance(attn, GatedDeltaNet):
            recurrent = ("scan" if reference else "fla") if variant == "kda+mha" else backend
            attn.full_sequence_backend = recurrent if recurrent in ("fla", "torch") else None
            if recurrent == "scan":
                attn.parallel_stride = None
            attn.checkpoint_scan = not args.save_activations or reference
            attn.fast_full = not args.unfused_gate or reference
            if not reference and attn.channel_decay:
                attn.kda_chunk_size = args.kda_chunk_size
                attn.kda_recompute = True if args.kda_recompute else None
                attn.kda_pack_qkv = args.kda_pack_qkv
    options = SimpleNamespace(device_batch_size=args.batch,
                              fused_ce="on" if not reference and args.fused_ce else "off")
    loss.configure(model, options, torch.device("cuda"))
    if not reference:
        model.recompute_mode = args.recompute
        if args.projection:
            projection.install(model)
        if args.norm:
            rmsnorm.install(model)
        if args.compile_model:
            from nanochat.gpt_compile import compile_gpt
            model = compile_gpt(model, dynamic=False)
    return model, config, counts, sdpa_kernel(SDPA[backend]) if backend in SDPA else nullcontext()


def runtime_metadata():
    def version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def run(*command):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        return result.stdout.strip() or result.stderr.strip()

    files = ("scripts/bench_kda_mha.py", "nanochat/attention/fla_train.py", "nanochat/attention/gdn.py",
             "nanochat/attention/config.py", "nanochat/attention/__init__.py", "nanochat/gpt.py")
    return dict(commit=run("git", "rev-parse", "HEAD"),
                source_hashes={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files},
                gpu=torch.cuda.get_device_name(),
                memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                driver=run("/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
                if Path("/usr/lib/wsl/lib/nvidia-smi").exists() else None,
                cuda=torch.version.cuda,
                versions={name: version(name) for name in ("torch", "triton", "flash-attn", "fla-core")})


def data(args, length, device, metadata=None):
    if args.dataset is not None:
        tokenizer = RustBPETokenizer.from_directory(args.tokenizer)
        if tokenizer.get_vocab_size() != 13000:
            raise ValueError("Expected the project's 13000-token tokenizer")
        if metadata is not None:
            metadata["tokenizer_sha256"] = tokenizer_sha256(tokenizer)
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, args.batch, length, "train", buffer_size=8, device=device,
            data_dir=args.dataset, shuffle_seed=args.seed, independent_documents=args.documents)
        while True:
            x, y, state, *docs = next(loader)
            if metadata is not None and "loader_config" not in metadata:
                metadata["loader_config"] = state.get("config")
            yield x, y, {"document_ids": docs[0]} if docs else {}, state["batch_metrics"]["supervised_tokens"]
    else:
        rng = torch.Generator(device=device).manual_seed(args.seed + 1)
        tokens = torch.randint(13000, (args.batch, length + 1), device=device, generator=rng)
        docs = {}
        y = tokens[:, 1:]
        if args.documents:
            ids = (torch.arange(length, device=device) >= length // 2).long().expand(args.batch, -1)
            docs["document_ids"] = ids
            y = y.clone()
            y[:, length // 2 - 1] = -1
        valid = args.batch * (length - int(args.documents))
        while True:
            yield tokens[:, :-1], y, docs, valid


def finite_state(model, optimizer):
    values = [p for p in model.parameters()]
    values += [p.grad for p in model.parameters() if p.grad is not None]
    values += [value for state in optimizer.state.values() for value in state.values()
               if torch.is_tensor(value)]
    if not all(torch.stack([torch.isfinite(value).all().to("cuda") for value in values]).tolist()):
        raise ValueError("Nonfinite parameter, gradient, or optimizer state")


def optimizer_for(model, tokens):
    scale = base_batch_lr_scale(tokens)
    optimizer = model.setup_optimizer(matrix_optimizer="muon", embedding_lr=.3 * scale,
                                      unembedding_lr=.008 * scale, matrix_lr=.02 * scale,
                                      scalar_lr=.5 * scale)
    optimizer.set_gradient_policy(1.0)
    return optimizer


def optimizer_step(optimizer, eager):
    with torch.compiler.set_stance("force_eager") if eager else nullcontext():
        optimizer.step()


def normalize_accumulated_gradients(model, nominal, supervised):
    if not supervised:
        raise RuntimeError("Zero supervised tokens")
    if supervised != nominal:
        torch._foreach_mul_([p.grad for p in model.parameters() if p.grad is not None], nominal / supervised)


def checked_kernels(model, options, profiler=None):
    recurrent = [block.attn.last_gdn_backend for block in model.transformer.h
                 if isinstance(block.attn, GatedDeltaNet)]
    expected_path = ("fla" if options.arch == "kda+mha" else
                     {"fla": "fla", "scan": "scan", "chunk": "chunk_delta", "torch": "chunk_delta"}
                     .get(options.backend))
    if expected_path and set(recurrent) != {expected_path}:
        raise RuntimeError(f"Expected {expected_path} on every recurrent layer, got {recurrent}")
    operators = [] if profiler is None else [evt.key for evt in profiler.key_averages()]
    if operators and recurrent and set(recurrent) == {"fla"}:
        expected = "chunk_kda" if options.arch in ("kda", "kda+mha") else "chunk_gated_delta_rule"
        if not any(expected.lower() in name.lower() or
                   (expected == "chunk_kda" and "ChunkKDA" in name) or
                   (expected != "chunk_kda" and "ChunkGatedDeltaRule" in name) for name in operators):
            raise RuntimeError(f"Profiler did not observe {expected}")
    return dict(dense_backend=model.attention_backend, recurrent=recurrent, attention_operators=[
        name for name in operators if any(key in name.lower() for key in
                                          ("kda", "delta", "flash", "efficient_attention", "cudnn_attention",
                                           "scaled_dot_product", "causal_conv"))])


def numerics(args):
    """Compare identical initial weights and tokens at a bounded reference shape."""
    length = args.numerics_length if args.numerics_length is not None else min(args.length, 128)
    source = data(args, length, "cuda")
    batches = []
    microbatch_targets = []
    for _ in range(args.accum):
        x, y, options, supervised = next(source)
        # The packed loader may reuse its staging tensors on every yield.
        batches.append((x.clone(), y.clone(), {key: value.clone() for key, value in options.items()}))
        microbatch_targets.append(supervised)
    valid = sum(microbatch_targets)
    nominal = args.batch * length * args.accum
    if not valid:
        raise ValueError("Zero supervised tokens in numerical comparison")
    snapshots = []
    execution = None
    for reference in (True, False):
        model, _, _, context = build(args, length, reference)
        weights = getattr(model, "_orig_mod", model)
        opt = optimizer_for(model, args.length * args.batch * args.accum)
        # Exercise the recurrent weights immediately, independent of the
        # production zero-initialized residual output projections.
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=.02)
        with context:
            with torch.no_grad():
                logits = torch.cat([model(x, **options).float().cpu() for x, _, options in batches])
            if args.graph and not reference:
                model.require_graph = True
                graph = GraphedTrainStep(model, {}, single_backward=args.accum == 1,
                                         preserve_none=True, isolated_warmup=True)
                losses = [graph(x, y, nominal, options.get("document_ids")) for x, y, options in batches]
                if graph.replays != args.accum or graph.fallbacks:
                    raise RuntimeError("Numerical comparison did not replay every microbatch")
            else:
                losses = []
                for x, y, options in batches:
                    total = model(x, y, loss_reduction="sum", **options)
                    (total / nominal).backward()
                    losses.append(total.detach())
            result = torch.stack(losses).sum() / valid
            normalize_accumulated_gradients(weights, nominal, valid)
            grads = gradient(weights)
            optimizer_step(opt, args.eager_optimizer and not reference)
            finite_state(model, opt)
            if not reference:
                execution = checked_kernels(model, args)
            snapshots.append((logits, result.detach().cpu(), grads,
                              {k: p.detach().cpu() for k, p in weights.named_parameters()},
                              {name: {str(key): value.detach().float().cpu() for key, value in opt.state[p].items()
                                      if torch.is_tensor(value)} for name, p in weights.named_parameters()}))
        del opt, model
    expected, actual = snapshots
    assert_finite_close(actual[0], expected[0], name="logits", atol=.03, rtol=.02)
    assert_finite_close(actual[1], expected[1], name="loss", atol=.01, rtol=0)
    comparison = compare_gradients(expected[2], actual[2])
    failures = {}
    if actual[3].keys() != expected[3].keys():
        raise ValueError("Updated parameter names differ")
    for name, value in actual[3].items():
        if value.shape != expected[3][name].shape:
            raise ValueError(f"Updated parameter shape differs for {name}")
        close = torch.isclose(value, expected[3][name], atol=6e-4, rtol=1e-5)
        if not close.all():
            failures[name] = dict(count=int((~close).sum()),
                                  max_absolute=float((value.float() - expected[3][name].float()).abs().max()))
    state_left = {f"{name}.{key}": value for name, group in expected[4].items() for key, value in group.items()}
    state_right = {f"{name}.{key}": value for name, group in actual[4].items() for key, value in group.items()}
    try:
        state_comparison = compare_gradients(state_left, state_right)
    except (ValueError, AssertionError) as error:
        state_comparison = {"error": str(error)}
    norms = [math.sqrt(sum(float(g.double().square().sum()) for g in snapshot[2].values() if g is not None))
             for snapshot in snapshots]
    return dict(length=length, accepted=not failures and "error" not in state_comparison,
                microbatches=len(batches), microbatch_targets=microbatch_targets, effective_tokens=valid,
                reference_loss=float(expected[1]), candidate_loss=float(actual[1]),
                reference_grad_norm=norms[0], candidate_grad_norm=norms[1], execution=execution,
                update_failures=failures, optimizer_state=state_comparison, **comparison)


def trial(args):
    data_metadata = {}
    source = data(args, args.length, "cuda", data_metadata)
    model, cfg, counts, context = build(args, args.length)
    tokens = args.length * args.batch * args.accum
    optimizer = optimizer_for(model, tokens)
    first_param = model.transformer.wte.weight
    starting_embedding = first_param.detach().clone()
    gcapture = (GraphedTrainStep(model, {}, single_backward=args.accum == 1, preserve_none=True)
                if args.graph else None)
    model.require_graph = args.graph
    # The graph checks the divisor on every replay. Match BASE's host scalar
    # so that checking equality never synchronizes a CUDA scalar.
    divisor = tokens
    initial_steps = []
    graph_first_step = None
    stage_events = {}
    profiling_steps = False

    @contextmanager
    def label(name):
        with torch.profiler.record_function(name) if profiling_steps else nullcontext():
            if profiling_steps and name in ("experiment/forward_loss", "experiment/backward",
                                            "experiment/optimizer"):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                yield
                end.record()
                stage_events.setdefault(name, []).append((start, end))
            else:
                yield

    def annotate(module, method, name):
        original = getattr(module, method)

        @wraps(original)
        def measured(*args, **kwargs):
            with label(name):
                return original(*args, **kwargs)

        setattr(module, method, measured)

    def step():
        optimizer.zero_grad(set_to_none=True)
        values = []
        supervised = 0
        for _ in range(args.accum):
            with label("experiment/data"):
                x, y, options, valid = next(source)
                supervised += valid
            if gcapture is not None:
                total = gcapture(x, y, divisor)
            else:
                with label("experiment/forward_loss"):
                    total = model(x, y, loss_reduction="sum", **options)
                with label("experiment/backward"):
                    (total / divisor).backward()
            values.append(total.detach())
        normalize_accumulated_gradients(model, tokens, supervised)
        with label("experiment/optimizer"):
            optimizer_step(optimizer, args.eager_optimizer)
        return torch.stack(values).sum(), supervised

    activity = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with context:
        for _ in range(args.warmup):
            start = time.perf_counter()
            capture_pending = gcapture is not None and gcapture.graph is None
            step()
            torch.cuda.synchronize()
            initial_steps.append(time.perf_counter() - start)
            if capture_pending and gcapture.graph is not None:
                graph_first_step = initial_steps[-1]
        torch.cuda.reset_peak_memory_stats()
        if args.profile:
            if not args.graph and not args.compile_model:
                for block in model.transformer.h:
                    annotate(block.attn, "forward", "experiment/attention")
                    annotate(block.mlp, "forward", "experiment/ffn")
                    method = "project_inputs" if isinstance(block.attn, GatedDeltaNet) else "project"
                    if not args.projection:
                        annotate(block.attn, method, "experiment/qkv_and_preprocessing")
            profiling_steps = True
            with torch.profiler.profile(activities=activity) as profiler:
                for _ in range(args.steps):
                    step()
                torch.cuda.synchronize()
            profiler.export_chrome_trace(str(args.out.with_suffix(".trace.json")))
            operators = {evt.key: dict(calls=evt.count, device_time_us=evt.device_time_total,
                                       self_device_time_us=evt.self_device_time_total)
                         for evt in profiler.key_averages()}
            return dict(status="profile", model=vars(cfg), layer_counts=counts, operators=operators,
                        gpu_events=sum(evt.device_type == torch.autograd.DeviceType.CUDA
                                       for evt in profiler.events()),
                        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                        warmup_step_seconds=initial_steps, graph_capture_step_seconds=graph_first_step,
                        cuda_stage_ms={key: sum(a.elapsed_time(b) for a, b in pairs) / args.steps
                                       for key, pairs in stage_events.items()},
                        **checked_kernels(model, args, profiler))
        else:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
            losses, effective = [], 0
            cpu_before = resource.getrusage(resource.RUSAGE_SELF)
            start = time.perf_counter()
            events[0].record()
            for boundary in events[1:]:
                total, supervised = step()
                losses.append(total)
                effective += supervised
                boundary.record()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            cpu_after = resource.getrusage(resource.RUSAGE_SELF)
            cpu_seconds = cpu_after.ru_utime - cpu_before.ru_utime + cpu_after.ru_stime - cpu_before.ru_stime
            phases = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    device_free, device_total = torch.cuda.mem_get_info()
    process_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    measured_losses = torch.stack(losses).tolist()
    if not all(math.isfinite(value) for value in measured_losses):
        raise ValueError("Nonfinite loss")
    finite_state(model, optimizer)
    if not optimizer.state or torch.equal(starting_embedding, first_param):
        raise ValueError("Optimizer did not update embeddings")
    if gcapture and (gcapture.fallbacks or gcapture.replays < args.steps * args.accum):
        raise RuntimeError("CUDA graph did not replay every measured microstep")
    return dict(status="ok", model=vars(cfg), layer_counts=counts,
                data_metadata=data_metadata,
                parameters=sum(p.numel() for p in model.parameters()),
                optimizer_lrs=[group["lr"] for group in optimizer.param_groups],
                tokens_per_update=tokens, effective_tokens=effective,
                wall_tokens_s=tokens * args.steps / elapsed, effective_tokens_s=effective / elapsed,
                cuda_span_tokens_s=tokens * args.steps / (sum(phases) / 1000),
                wall_seconds=elapsed, process_cpu_core_pct=100 * cpu_seconds / elapsed,
                cuda_step_ms=phases, p50_step_ms=statistics.median(phases),
                p95_step_ms=sorted(phases)[math.ceil(.95 * len(phases)) - 1],
                peak_allocated_mib=peak_allocated / 2**20, peak_reserved_mib=peak_reserved / 2**20,
                device_free_after_timing_mib=device_free / 2**20,
                device_total_reported_mib=device_total / 2**20,
                process_peak_rss_mib=process_peak_rss / 1024,
                losses_sum=measured_losses, warmup_step_seconds=initial_steps,
                graph_capture_step_seconds=graph_first_step,
                graph_replays=gcapture.replays if gcapture else 0,
                graph_fallbacks=gcapture.fallbacks if gcapture else 0, **checked_kernels(model, args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("mha", "kda", "gdn", "kda+mha"), required=True)
    parser.add_argument("--backend", choices=(*DENSE, *RECURRENT), required=True)
    parser.add_argument("--reference-backend", choices=(*DENSE, *RECURRENT),
                        help="Numerical baseline for an isolated optimization comparison")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--numerics-length", type=int,
                        help="Reference context length, capped at 128 by default")
    for key, default in dict(length=512, batch=1, accum=1, seed=217, ffn=1408, warmup=20,
                             steps=30, chunk_size=256, loss_chunk_size=0).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    parser.add_argument("--recompute", choices=("off", "alternate", "block"), default="off")
    parser.add_argument("--kda-chunk-size", type=int, choices=(32, 64), default=64)
    for flag in ("profile", "numerics", "graph", "documents", "fused-ce", "projection", "norm",
                 "compile-model", "unfused-gate", "save-activations", "kda-recompute", "kda-pack-qkv",
                 "unfused-swiglu", "eager-optimizer", "fuse-qkv"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.numerics_length is not None and (not args.numerics or not 1 <= args.numerics_length <= args.length):
        parser.error("--numerics-length requires --numerics and must be within the trial context")
    if bool(args.dataset) != bool(args.tokenizer):
        parser.error("--dataset and --tokenizer are required together")
    if args.graph and args.documents:
        parser.error("CUDA graph requires continuous input in this experiment")
    if args.graph and not args.numerics and args.warmup * args.accum < 4:
        parser.error("Warm up at least four CUDA graph microsteps before timing")
    backend_choices = DENSE if args.arch in ("mha", "kda+mha") else RECURRENT
    if args.backend not in backend_choices or (args.reference_backend and args.reference_backend not in backend_choices):
        parser.error("Backend and architecture do not match")
    if args.reference_backend and not args.numerics:
        parser.error("--reference-backend is available only with --numerics")
    if (args.kda_pack_qkv or args.kda_recompute or args.kda_chunk_size != 64) and not (
            (args.arch == "kda" and args.backend == "fla") or args.arch == "kda+mha"):
        parser.error("KDA chunk, layout and recompute options require FLA KDA layers")
    if args.fuse_qkv and args.arch not in ("mha", "kda+mha"):
        parser.error("The QKV projection ablation requires MHA layers")
    if (min(args.batch, args.accum, args.length, args.steps, args.ffn, args.chunk_size) < 1
            or args.warmup < 0 or args.loss_chunk_size < 0):
        parser.error("Invalid shape or step count")
    if args.out.exists() or (args.profile and args.out.with_suffix(".trace.json").exists()):
        parser.error("Choose a fresh output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    row = dict(arguments={key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()}, runtime=runtime_metadata())
    try:
        if args.numerics:
            row.update(status="numerics", numerics=numerics(args))
        else:
            row.update(trial(args))
    except torch.cuda.OutOfMemoryError as error:
        row.update(status="oom", error=str(error))
    except Exception as error:
        row.update(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(row, output, allow_nan=False, default=str, indent=2)


if __name__ == "__main__":
    main()
