"""Strict BASE parallel contract shared by torchrun launcher and workers."""

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate parallel config key: {key}")
        result[key] = value
    return result


def parse_document(raw):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    # Reject NaN/Infinity as well as floating-point overflow such as 1e999.
    json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return data


@dataclass(frozen=True)
class ParallelLayout:
    """Common dimension and policy checks. This class cannot launch workers."""

    data_parallel: int
    nodes: int = 1
    expert_parallel: int = 1
    reducer: str = "native"
    recompute: str = "off"
    bucket_cap_mb: int = 25
    activation_mib: int = 0
    reserve_mib: int = 4096
    distributed_checkpoint: bool = True
    fsdp: bool = False
    tensor_parallel: int = 1
    pipeline_parallel: int = 1
    sequence_parallel: int = 1
    context_parallel: int = 1

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name in ("fsdp", "distributed_checkpoint"):
                if type(value) is not bool:
                    raise ValueError(f"{name} requires a boolean")
            elif name not in ("reducer", "recompute") and (
                    type(value) is not int or value < (0 if name == "activation_mib" else 1)):
                raise ValueError(f"invalid integer {name}={value!r}")
        if self.world_size % self.nodes:
            raise ValueError("world size must divide evenly over nodes")
        if self.sequence_parallel not in (1, self.tensor_parallel):
            raise ValueError("sequence_parallel must be 1 or share the tensor_parallel group")
        if self.reducer not in ("native", "ddp"):
            raise ValueError("reducer must be native or ddp")
        if self.recompute not in ("off", "block", "alternate", "mlp"):
            raise ValueError("unsupported activation recomputation mode")
        if self.data_parallel == 1 and (self.fsdp or self.reducer == "ddp"):
            raise ValueError("FSDP2 and DDP need multiple data replicas")
        if self.fsdp and (self.reducer != "native" or self.expert_parallel != 1 or self.recompute != "off"):
            raise ValueError("block FSDP2 requires native optimizer, no expert parallelism and recompute=off")
        if self.expert_parallel not in (1, self.data_parallel):
            raise ValueError("expert_parallel must be 1 or span the entire data group")
        if self.reducer == "ddp" and self.expert_parallel != 1:
            raise ValueError("DDP must not broadcast or average rank-private experts")
        if self.reducer != "ddp" and self.bucket_cap_mb != 25:
            raise ValueError("bucket_cap_mb applies only to DDP")
        if not self.distributed_checkpoint:
            raise ValueError("per-rank optimizer, packer and RNG checkpointing is required")

    @property
    def world_size(self):
        # EP owns contiguous experts over DP. SP partitions activations within TP.
        return self.data_parallel * self.tensor_parallel * self.pipeline_parallel * self.context_parallel

    @property
    def local_size(self):
        return self.world_size // self.nodes

    def check_experts(self, experts):
        if self.expert_parallel > 1 and (not experts or experts % self.expert_parallel):
            raise ValueError("expert count must be nonzero and divisible by expert_parallel")


@dataclass(frozen=True)
class ParallelConfig(ParallelLayout):
    """Runtime-only contract. Static layouts never bypass this gate."""

    @classmethod
    def read(cls, path):
        data = parse_document(Path(path).read_bytes())
        if not isinstance(data, dict) or set(data) != {"parallel"} or not isinstance(data["parallel"], dict):
            raise ValueError("expected one top-level 'parallel' object")
        try:
            return cls(**data["parallel"])
        except TypeError as exc:
            raise ValueError(f"invalid parallel fields: {exc}") from exc

    def __post_init__(self):
        super().__post_init__()
        if any(axis != 1 for axis in (
                self.tensor_parallel, self.pipeline_parallel, self.sequence_parallel, self.context_parallel)):
            raise ValueError("TP/PP/SP/CP require separate matrix ownership, attention and recovery contracts")
        if self.data_parallel < 2:
            raise ValueError("use unwrapped BASE for one process")

    def contract(self):
        return {"format": "base-parallel-v1", "strict_replay": os.getenv("NANOCHAT_STRICT_REPLAY") == "1",
                **asdict(self)}

    def prepare(self, args, supplied, base_dir, env=None):
        env = os.environ if env is None else env
        world = int(env.get("WORLD_SIZE", -1))
        local = int(env.get("LOCAL_WORLD_SIZE", -1))
        rank = int(env.get("RANK", -1))
        local_rank = int(env.get("LOCAL_RANK", -1))
        if (world != self.data_parallel or local != self.local_size
                or not 0 <= rank < world or local_rank != rank % local):
            raise ValueError("torchrun rank, WORLD_SIZE or LOCAL_WORLD_SIZE conflicts with parallel config")
        if not args.model_tag or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.model_tag):
            raise ValueError("parallel BASE requires an explicit, single-component --model-tag")
        for name, value in (("expert_parallel", self.expert_parallel > 1),
                            ("recompute", self.recompute), ("cuda_graph", "off")):
            if supplied(name) and getattr(args, name) != value:
                raise ValueError(f"--{name.replace('_', '-')} conflicts with parallel config")
            setattr(args, name, value)
        if args.compile_graph_model or args.continual_config or args.muon_update_chunk:
            raise ValueError("parallel BASE excludes graph compilation, continual mixing and chunked Muon")
        if int(env.get("TORCHELASTIC_MAX_RESTARTS", 0)):
            if env.get("TORCHELASTIC_RUN_ID", "").lower() in ("", "none", "default"):
                raise ValueError("automatic restart requires a unique torchrun rendezvous ID")
            if args.gpu_budget_hours is not None:
                raise ValueError("automatic restart cannot account for uncommitted GPU budget")
            if args.save_every <= 0 and args.save_every_seconds <= 0:
                raise ValueError("automatic restart requires periodic full checkpoints")
        directory = Path(base_dir) / "base_checkpoints" / args.model_tag
        if int(env.get("TORCHELASTIC_RESTART_COUNT", 0)):
            from nanochat.checkpoint_manager import find_last_step
            # Every rank must see the same newest *published* complete checkpoint.
            # A launch without a checkpoint must fail rather than silently rewind.
            args.resume_from_step = find_last_step(directory, purpose="resume")
        elif (args.resume_from_step == -1 and not getattr(args, "resume", False)
              and directory.exists() and any(directory.iterdir())):
            raise ValueError("use a fresh --model-tag or explicitly resume an existing checkpoint")

    def check_model(self, args, model, dtype):
        if args.cuda_graph != "off" or args.recompute != self.recompute:
            raise ValueError("effective runtime switches differ from parallel config")
        if args.expert_parallel != (self.expert_parallel > 1):
            raise ValueError("effective expert placement differs from parallel config")
        self.check_experts(model.config.experts)
        if self.reducer == "ddp":
            if model.config.experts or args.length_warmup or args.gap_every or args.fp8:
                raise ValueError("DDP requires a dense, fixed-shape BASE model without GAP or FP8")
            if str(dtype) not in ("torch.bfloat16", "torch.float32"):
                raise ValueError("DDP currently supports BF16/FP32 only")
        if self.fsdp:
            if args.attention != "mha" and not (args.attention or "").startswith("gqa-"):
                raise ValueError("block FSDP2 is restricted to dense MHA/GQA")
            if (args.matrix_optimizer != "muon" or args.gdn_qkv_split != "whole" or args.muon_update_chunk
                    or args.native_ablation or args.length_warmup or args.gap_every or args.fp8
                    or args.residual_gate_probe_every or args.mtp_depth or model.config.experts
                    or model.config.mx_qat or model.stream_readout is not None or model.vision is not None
                    or model.mtp_layer is not None or any(block.ple is not None for block in model.transformer.h)):
                raise ValueError("FSDP2 requires dense fixed-length BASE, whole-matrix Muon and no auxiliary heads")
            if str(dtype) not in ("torch.bfloat16", "torch.float32"):
                raise ValueError("FSDP2 requires BF16/FP32")
            if args.sample_every > 0 or args.core_metric_every > 0 or args.eval_every > 0:
                raise ValueError("disable evaluation, sampling and CORE during FSDP2, evaluate the published model offline")
            for name, p in model.transformer.h.named_parameters():
                if p.ndim != 2 or not p.requires_grad or p.shape[0] % self.data_parallel:
                    raise ValueError(f"FSDP2 requires trainable block matrices evenly divisible by ranks: {name}")

    def check_restart(self, metadata, env=None):
        env = os.environ if env is None else env
        if (int(env.get("TORCHELASTIC_MAX_RESTARTS", 0))
                and metadata.get("optimization_run", {}).get("budget") is not None):
            raise ValueError("automatic restart cannot account for the resumed campaign's GPU budget")
        if int(env.get("TORCHELASTIC_RESTART_COUNT", 0)):
            run_id = env.get("TORCHELASTIC_RUN_ID", "")
            if run_id.lower() in ("", "none", "default") or metadata.get("parallel_run_id") != run_id:
                raise ValueError("automatic restart cannot select a checkpoint from another launch")
