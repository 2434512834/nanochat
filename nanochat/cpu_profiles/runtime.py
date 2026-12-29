"""Opt-in CPU training execution policy and replay checks."""

from dataclasses import dataclass, replace
from functools import lru_cache
import os
import platform

from .hardware import Host, detect, peak_rss_bytes


def add_options(parser):
    parser.add_argument("--cpu-profile", choices=("auto", "reference", "optimized"))
    parser.add_argument("--cpu-threads", type=int, help="Intra-op CPU threads per local rank")
    parser.add_argument("--cpu-interop-threads", type=int, help="Inter-op CPU threads per local rank")
    parser.add_argument("--cpu-numa", choices=("auto", "off"), help="Select CPU placement from visible NUMA topology")
    parser.add_argument("--cpu-compile", choices=("auto", "eager", "inductor"))
    parser.add_argument("--cpu-attention", choices=("reference", "grouped", "native-bf16"),
                        help="CPU SDPA candidate; reference preserves FP32 promotion")
    parser.add_argument("--cpu-data-parallel", action="store_true", help="Explicitly admit torchrun CPU Gloo")
    parser.add_argument("--cpu-memory-mib", type=int, help="Per-process CPU RSS budget")


def _torch():
    import torch
    return torch


def library_configuration():
    torch = _torch()
    return {
        "torch": str(torch.__version__),
        "onednn": torch.backends.mkldnn.is_available(),
        "mkl": torch.backends.mkl.is_available(),
        "openmp": torch.backends.openmp.is_available(),
        "compiler": hasattr(torch, "compile"),
        "parallel_configuration": torch.__config__.parallel_info(),
        "build_configuration": torch.__config__.show(),
    }


def apply_strict_cpu_matmul():
    torch = _torch()
    if not torch.backends.mkldnn.is_available():
        return
    matmul = getattr(torch.backends.mkldnn, "matmul", None)
    if matmul is not None and hasattr(matmul, "fp32_precision"):
        if matmul.fp32_precision != "ieee":
            matmul.fp32_precision = "ieee"
        if matmul.fp32_precision != "ieee":
            raise RuntimeError("oneDNN did not apply IEEE FP32 matmul")


def matmul_probe(dtype="float32"):
    torch = _torch()
    from torch.profiler import ProfilerActivity, profile

    compute = getattr(torch, dtype)
    generator = torch.Generator(device="cpu").manual_seed(4831)
    with torch.inference_mode(False), torch.enable_grad(), profile(activities=[ProfilerActivity.CPU]) as events:
        x, w = (torch.randn(128, 256, generator=generator).to(compute).requires_grad_() for _ in range(2))
        y = torch.nn.functional.linear(x, w)
        grads = torch.autograd.grad(y.float().square().mean(), (x, w))
    output = (y, *grads)
    if not all(value.dtype == compute and torch.isfinite(value).all() and torch.count_nonzero(value)
               for value in output):
        raise RuntimeError("CPU matmul probe produced invalid forward or backward results")
    with torch.inference_mode(False), torch.enable_grad():
        x64, w64 = (value.detach().double().requires_grad_() for value in (x, w))
        expected = torch.nn.functional.linear(x64, w64)
        reference = (expected, *torch.autograd.grad(expected.square().mean(), (x64, w64)))
    errors = {name: float((actual.detach().double() - wanted.detach()).norm() / wanted.detach().norm())
              for name, actual, wanted in zip(("output", "input_gradient", "weight_gradient"), output, reference)}
    if max(errors.values()) > (0.01 if dtype == "bfloat16" else 1e-6):
        raise RuntimeError(f"CPU {dtype} matmul differs from the FP64 reference: {errors}")
    return {"dtype": dtype, "shape": [128, 256, 128],
            "relative_l2": errors,
            "operations": sorted({event.key for event in events.key_averages()
                                  if "mm" in event.key or "backward" in event.key.lower()})}


@lru_cache(maxsize=8)
def admit_native_bf16():
    host = detect()
    if not host.native_bf16:
        raise RuntimeError("CPU bfloat16 is not validated on this host: no native BF16 ISA is visible")
    if not _torch().backends.mkldnn.is_available():
        raise RuntimeError("CPU bfloat16 requires a PyTorch build with oneDNN")
    return matmul_probe("bfloat16")


@dataclass(frozen=True)
class Execution:
    profile: str
    compile: str
    attention: str
    threads: int
    interop: int
    numa: str
    partitions: tuple[tuple[int, ...], ...]
    local_rank: int
    world_size: int
    memory_limit: int | None
    host: Host

    def contract(self):
        torch = _torch()
        # Logical CPU numbering can change without changing the computation.
        return {"version": 1, "profile": self.profile, "compile": self.compile, "attention": self.attention,
                "threads": self.threads, "interop": self.interop, "numa": self.numa,
                "world_size": self.world_size, "partition_sizes": [len(part) for part in self.partitions],
                "cpu_model": self.host.model, "architecture": self.host.architecture,
                "features": list(self.host.features), "torch_version": str(torch.__version__),
                "onednn": torch.backends.mkldnn.enabled, "deterministic": torch.are_deterministic_algorithms_enabled()}

    def apply(self):
        torch = _torch()
        if self.numa == "auto" and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, self.partitions[self.local_rank])
        torch.set_num_threads(self.threads)
        if torch.get_num_interop_threads() != self.interop:
            torch.set_num_interop_threads(self.interop)
        apply_strict_cpu_matmul()
        self.check_rss()

    def check_rss(self):
        if self.memory_limit is not None:
            rss = peak_rss_bytes()
            if rss > self.memory_limit:
                raise RuntimeError(f"CPU peak RSS {rss} exceeds the configured budget of {self.memory_limit} bytes")

    def check_update_memory(self, device):
        if self.memory_limit is None:
            return
        import torch.distributed as dist

        rss = peak_rss_bytes()
        if dist.is_initialized():
            maximum = _torch().tensor(rss, device=device)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            rss = int(maximum.item())
        if rss > self.memory_limit:
            raise RuntimeError(f"CPU peak RSS {rss} exceeds the configured budget of {self.memory_limit} bytes")

    def check_model_memory(self, model, batch, context):
        if self.memory_limit is None:
            return
        # Lower bound for resident model state, optimizer moments/gradients and output tensors.
        state = sum(param.numel() * 12 for param in model.parameters() if param.requires_grad)
        logits = 4 * batch * context * model.config.vocab_size
        if peak_rss_bytes() + state + logits > self.memory_limit:
            raise RuntimeError("CPU model and microbatch lower-bound memory estimate exceeds the RSS budget")
        self.check_rss()

    def configure_model(self, model):
        from nanochat.attention.dense import CausalSelfAttention
        from nanochat.flash_attention import SDPA

        if self.attention == "native-bf16":
            if model.compute_dtype != _torch().bfloat16:
                raise ValueError("Native CPU BF16 attention requires --compute-dtype=bfloat16")
            from .probes import admit_native_attention

            if model.config.attention_dropout or any(type(block.attn) is not CausalSelfAttention
                                                     for block in model.transformer.h):
                raise ValueError("Native CPU BF16 SDPA requires standard dense attention without dropout")
            admit_native_attention(model.config.n_head, model.config.n_kv_head, model.config.attention_head_dim)
        if self.attention != "reference":
            if model._attention_backend != SDPA:
                raise ValueError("CPU attention optimization requires SDPA")
            model._attention_backend = replace(SDPA, cpu_attention=self.attention)
        if model.compute_dtype == _torch().bfloat16:
            if model.config.embedding_precision != "C":
                raise ValueError("CPU BF16 requires FP32 embedding precision C")
            model.cpu_fp32_optimizer = True
            model.lm_head.fp32_cpu_backward = True


def prepare(args, device_type, parser):
    try:
        execution = select(args, device_type)
        if execution is not None:
            execution.apply()
    except (RuntimeError, ValueError, OSError) as error:
        parser.error(str(error))
    return execution


def select(args, device_type, environ=None, *, host=None):
    environ = os.environ if environ is None else environ
    options = ("cpu_profile", "cpu_threads", "cpu_interop_threads", "cpu_numa",
               "cpu_compile", "cpu_attention", "cpu_data_parallel", "cpu_memory_mib")
    if not any(getattr(args, name, None) for name in options) and not any(
            getattr(args, name, None) == 0 for name in ("cpu_threads", "cpu_interop_threads", "cpu_memory_mib")):
        return None
    if device_type != "cpu":
        raise ValueError("CPU profile options require --device-type=cpu")
    host = host or detect()
    profile = args.cpu_profile or "auto"
    local_size = int(environ.get("LOCAL_WORLD_SIZE", "1"))
    local_rank = int(environ.get("LOCAL_RANK", "0"))
    world = int(environ.get("WORLD_SIZE", "1"))
    if not 0 <= local_rank < local_size <= world:
        raise ValueError("Invalid CPU local-rank topology")
    if args.cpu_data_parallel and local_size != world:
        raise ValueError("CPU data parallel execution currently requires all ranks on one host")
    if local_size > host.thread_budget:
        raise ValueError("CPU local ranks exceed the affinity or cgroup CPU budget")
    budget = host.thread_budget // local_size
    preferred = host.spread[: min(host.thread_budget, len(host.cores))] if local_size <= len(host.cores) else host.spread
    threads = args.cpu_threads
    if threads is None:
        threads = min(budget, max(1, len(preferred) // local_size)) if profile == "optimized" else 1
    interop = args.cpu_interop_threads if args.cpu_interop_threads is not None else 1
    if not 1 <= threads <= budget or not 1 <= interop <= budget:
        raise ValueError(f"CPU intra-op and inter-op counts must fit the per-rank CPU budget ({budget})")
    numa = args.cpu_numa or ("off" if profile == "reference" else "auto")
    if numa == "auto":
        available = host.spread[:host.thread_budget]
        # Keep complete physical cores together where the requested per-rank
        # budget allows it. The ordering uses NUMA locality for multi-node hosts.
        if len(host.numa_nodes) > 1:
            ordered = sorted(available, key=lambda cpu: next((node for node, cpus in host.numa_nodes if cpu in cpus), -1))
            available = tuple(ordered)
        if threads * local_size <= len(preferred) and len(host.numa_nodes) <= 1:
            available = preferred
        partitions = tuple(available[i*threads:(i+1)*threads] for i in range(local_size))
    else:
        partitions = tuple(host.affinity for _ in range(local_size))
    compile_mode = args.cpu_compile or "auto"
    compile_mode = "eager" if compile_mode == "auto" else compile_mode
    attention = args.cpu_attention or "reference"
    if profile == "reference" and (compile_mode != "eager" or attention != "reference"):
        raise ValueError("The reference CPU profile requires eager execution and reference SDPA")
    if compile_mode == "inductor":
        from torch._dynamo import config
        if config.disable or environ.get("TORCHDYNAMO_DISABLE") == "1":
            raise ValueError("--cpu-compile=inductor conflicts with TORCHDYNAMO_DISABLE")
    memory = args.cpu_memory_mib
    if memory is not None:
        if memory <= 0:
            raise ValueError("--cpu-memory-mib must be positive")
        memory *= 1024 ** 2
        if host.available_bytes is not None and memory * local_size > host.available_bytes:
            raise ValueError("Requested RSS budgets exceed available CPU memory")
    return Execution(profile, compile_mode, attention, threads, interop, numa, partitions, local_rank, world, memory, host)


def validate_resume(metadata, execution):
    saved = metadata.get("cpu_execution")
    actual = execution.contract() if execution is not None else None
    if saved != actual:
        raise ValueError("CPU execution differs from the checkpoint; repeat its CPU profile and launch settings")
