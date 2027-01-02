"""Matched-input single-GPU measurements using production stage components."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from itertools import repeat
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
from time import perf_counter
from types import SimpleNamespace

import torch

from nanochat.attention_report import package_version
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.gpt_compile import compiler_activity
from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.gpu_profiles.stage_graph import enable_training_graphs
from nanochat.stage_prefetch import Transfer, batches, pair_plan
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.stage_optimizer import make_optimizer, prepare_stage_update
from scripts.chat_rl_rollout import policy_logp, tensorize_rollouts
from scripts.rlvr_train import backward_group
from scripts.performance_audit.trace_summary import summarize


CASES = {
    "base": ("dense", "fused", "fa2", "graph", "fp8", "sdpa-flash", "sdpa-auto"),
    "sft": ("dense", "sparse", "inductor", "packed", "packed-fa2", "packed-auto", "packed-efficient"),
    "rl": ("dense", "active", "inductor"),
    "rlvr": ("dense", "active"),
    "dpo": ("dense", "flat", "skip", "batch", "cache", "inductor"),
    "cpt": ("dense",),
    "distill": ("dense", "active"),
    "rl-rollout": ("cached", "full-prefix"),
    "rlvr-rollout": ("serial", "cached-single")
}


def command(*args):
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def environment():
    gpu_fields = "name,driver_version,memory.total,compute_cap"
    return dict(commit=command("git", "rev-parse", "HEAD"), platform=platform.platform(),
                python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                gpu_count=torch.cuda.device_count(),
                gpu=command("nvidia-smi", f"--query-gpu={gpu_fields}", "--format=csv,noheader"),
                versions={p: package_version(p) for p in
                          ("triton", "flash-attn", "flash-linear-attention", "fla-core", "kernels", "nvidia-nccl-cu12")},
                precision=resolve_precision_policy("cuda", "bfloat16").as_dict())


def describe(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                p95=sorted(values)[math.ceil(.95 * len(values)) - 1], stdev=statistics.pstdev(values))


def build(seq, width, layers, vocab, seed, backend):
    torch.manual_seed(seed)
    config = GPTConfig(sequence_len=seq, vocab_size=vocab, n_embd=width, n_layer=layers,
                       n_head=width // 64, n_kv_head=max(1, width // 128), compute_dtype="bfloat16",
                       embedding_precision="C")
    model = GPT(config).cuda()
    model.init_weights()
    selected = model.configure_attention_backend("cuda", backend)
    if backend != selected:
        raise RuntimeError(f"requested {backend}, resolved {selected}")
    return model


class RolloutTokenIds:
    """Control-token IDs for synthetic integer prompts. No text decoding."""

    names = ("<|bos|>", "<|assistant_end|>", "<|python_start|>", "<|python_end|>",
             "<|output_start|>", "<|output_end|>")

    def get_bos_token_id(self):
        return 0

    def encode_special(self, name):
        return self.names.index(name)


class Workload:
    def __init__(self, args, stage, variant):
        self.stage, self.variant = stage, variant
        self.profile = False
        self.serialization = {}
        self.reference = self.graph = self.engine = self.input_batches = self.transfer = None
        self.projections = Counter()
        self.config = dict(seq=args.sequence, width=args.width, layers=args.layers, vocab=args.vocab)
        self.backend = variant if variant in ("fa2", "sdpa-flash", "sdpa-auto") else "sdpa"
        self.model = build(**self.config, seed=202601, backend=self.backend)
        if stage == "base":
            self.model.fused_softcap_ce = False
        if variant == "inductor":
            enable_training_graphs(self.model, required=False)
        if variant == "fused":
            from nanochat.gpu_profiles.loss import configure
            configure(self.model, SimpleNamespace(fused_ce="on", device_batch_size=2), torch.device("cuda"))
        if variant == "fp8":
            from nanochat.gpu_profiles.fp8 import enable
            self.serialization["fp8_preflight"] = enable(self.model, torch.device("cuda"), "tensorwise", lambda _: None)
        if variant == "graph":
            self.graph = GraphedTrainStep(self.model, {}, single_backward=True)

        width, vocab = args.sequence, args.vocab
        generator = torch.Generator().manual_seed(17)
        host = torch.randint(16, vocab, (2, width + 1), generator=generator)
        x, y = host[:, :-1], host[:, 1:].clone()
        masked = y.clone()
        masked[:, :width * 3 // 4] = -1
        self.prefills = self.generate = 0
        self.samples = 2
        self.positions = x.numel()
        self.targets = self.positions if stage in ("base", "cpt") else int((masked != -1).sum())
        self.pairs = int(stage == "dpo")
        self.x, self.y, self.masked = (t.cuda() for t in (x, y, masked))
        self.objective = self.example = None
        self.docs = None
        if variant.startswith("packed"):
            docs = torch.arange(width).div(width // 4, rounding_mode="floor").expand(2, -1).contiguous()
            self.docs = docs.cuda()
            packed_backend = {"packed-fa2": "fa2", "packed-auto": "sdpa-auto",
                              "packed-efficient": "sdpa-efficient"}.get(variant)
            if packed_backend:
                self.model.configure_attention_backend("cuda", packed_backend, packed=True)
        if stage in ("dpo", "distill", "cpt", "rlvr"):
            label = y if stage == "cpt" else masked.masked_fill(masked == -1, -100)
            if stage == "dpo":
                # Share the real prompt and retain unequal completion lengths.
                x[1, :width * 3 // 4] = x[0, :width * 3 // 4]
            rows = [(tokens.tolist(), labels.tolist()) for tokens, labels in zip(x, label)]
            if stage == "dpo":
                shorter = width - max(1, width // 8)
                rows[1] = tuple(column[:shorter] for column in rows[1])
            if stage in ("cpt", "distill"):
                rows = rows[:1]
            self.positions = sum(len(tokens) for tokens, _ in rows)
            self.targets = sum(sum(t != -100 for t in labels) for _, labels in rows)
            self.samples = len(rows)
            self.example = rows
            self.plan = pair_plan(rows)
        if stage == "rl":
            prompt_size = width * 3 // 4 + 1
            self.prompt = host[0, :prompt_size].tolist()
            self.metadata = [dict(finish_reason="length", generated_count=width + 1 - prompt_size,
                                  last_token_id=int(row[-1]), terminal_token_id=None,
                                  generated_token_ids=row[prompt_size:].tolist(),
                                  generated_sample_masks=[1] * (width + 1 - prompt_size)) for row in host]
            self.advantage = torch.tensor([1., -1.], device="cuda")
            self.transfer = Transfer("cuda")
        if stage == "dpo":
            self.reference = build(**self.config, seed=202602, backend=self.backend).eval().requires_grad_(False)
        if stage in ("cpt", "distill", "dpo"):
            options = SimpleNamespace(preference="dpo", beta=.2, simpo_margin=0.,
                                      batch_preference_pairs=variant == "batch",
                                      flat_completion_ce=variant == "flat",
                                      skip_prompt_logits=variant == "skip",
                                      response_active_only=variant == "active",
                                      reference_cache_size=4 if variant == "cache" else 0)
            self.objective = make_objective(stage, self.model, self.reference, options, "cuda")
            self.input_batches = batches(repeat((None, self.plan)), "cuda", region=self.region)
        if stage.endswith("rollout"):
            self.model.eval()
            self.engine = Engine(self.model, RolloutTokenIds())
            self.prompt = host[0, :width - args.generated].tolist()
            self.generate = args.generated * self.samples
            self.prefills = self.samples if stage == "rlvr-rollout" else 1
            self.targets, self.positions = 0, 0
        else:
            self.optimizer = (make_optimizer(self.model, SimpleNamespace(lr=.0003))
                              if stage in ("cpt", "distill", "dpo", "rlvr") else
                              self.model.setup_optimizer(matrix_lr=.0003, embedding_lr=.0003,
                                                         unembedding_lr=.0003, scalar_lr=.0003))

    def region(self, label):
        return torch.profiler.record_function(f"audit.{label}") if self.profile else nullcontext()

    def attach_modules(self):
        handles = []
        for owner, model in (("policy", self.model), ("reference", self.reference)):
            if model is None:
                continue
            # Hooks are deliberately excluded from all compiled/graph workloads.
            for label, module in [("lm_head", model.lm_head)] + [
                    pair for block in model.transformer.h for pair in
                    (("attention", block.attn), ("mlp", block.mlp)) if pair[1] is not None]:
                scopes = []

                def enter(_, xs, *, label=label, scopes=scopes, owner=owner):
                    if label == "lm_head":
                        self.projections[f"{owner}:{math.prod(xs[0].shape[:-1])}"] += 1
                    scope = self.region(label if owner == "policy" else f"reference_{label}")
                    scope.__enter__()
                    scopes.append(scope)

                def leave(*_, scopes=scopes):
                    if scopes:
                        scopes.pop().__exit__(None, None, None)

                handles.append(module.register_forward_pre_hook(enter))
                handles.append(module.register_forward_hook(leave, always_call=True))
            if owner == "reference":
                scopes = []

                def enter_reference(*_, scopes=scopes):
                    scope = self.region("reference_forward")
                    scope.__enter__()
                    scopes.append(scope)

                def leave_reference(*_, scopes=scopes):
                    if scopes:
                        scopes.pop().__exit__(None, None, None)

                handles.append(model.register_forward_pre_hook(enter_reference))
                handles.append(model.register_forward_hook(leave_reference, always_call=True))
        return handles

    def update(self):
        if self.engine is not None:
            return self.rollout()
        self.optimizer.zero_grad(set_to_none=True)
        with self.region("batch_preparation"):
            if self.stage == "rl":
                with self.region("host_to_device"):
                    _, x, y = tensorize_rollouts(self.prompt, self.metadata, 1, "cuda", transfer=self.transfer)
            elif self.input_batches is not None:
                with self.region("data_loading"):
                    _, prepared = next(self.input_batches)
        with self.region("forward"):
            if self.graph:
                with self.region("forward_backward_graph"):
                    loss = self.graph(self.x, self.y, self.targets) / self.targets
            elif self.stage == "rlvr":
                seq_a, seq_b = self.example
                with self.region("forward_backward_policy"):
                    backward_group(self.model, [(seq_a, 1.), (seq_b, -1.)], "cuda",
                                   1., active_only=self.variant == "active")
                loss = None
            elif self.stage == "rl":
                with self.region("loss"):
                    lp = policy_logp(self.model, x, y, sampled_tokens=self.targets if self.variant == "active" else None)
                    loss = -(lp * self.advantage[:, None]).sum() / self.targets
            elif self.objective is not None:
                with self.region("loss"):
                    loss, _ = self.objective(self.example, prepared)
            else:
                options = {}
                if self.variant == "sparse":
                    options.update(sparse_lm_head_capacity=self.targets, sparse_lm_head_targets_verified=True)
                if self.docs is not None:
                    options["document_ids"] = self.docs
                with self.region("loss"):
                    loss = self.model(self.x, self.masked if self.stage == "sft" else self.y, **options)
        if loss is not None and not self.graph:
            with self.region("backward"):
                loss.backward()
        with self.region("optimizer"):
            if self.stage in ("cpt", "distill", "dpo", "rlvr"):
                prepare_stage_update(self.model, SimpleNamespace(size=1))
            self.optimizer.step()
        return None if loss is None else loss.detach().clone()

    @torch.no_grad()
    def rollout(self):
        budget = self.generate // self.samples
        with self.region("rollout"):
            if self.stage == "rlvr-rollout":
                if self.variant == "serial":
                    return [list(self.model.generate(self.prompt, budget, temperature=1., top_k=50, seed=42 + i))
                            for i in range(self.samples)]
                return [self.engine_rollout(1, budget, 42 + i)[0] for i in range(self.samples)]
            return self.engine_rollout(self.samples, budget, 42)

    def engine_rollout(self, samples, budget, seed):
        def observe(phase, run):
            with self.region(phase):
                return run()

        sequences, _ = self.engine.generate_batch(
            self.prompt, num_samples=samples, max_tokens=budget, top_k=50,
            seed=seed, stop_on_terminal=False, enable_tools=False,
            full_prefix=self.variant == "full-prefix", phase_observer=observe)
        return [sequence[len(self.prompt):] for sequence in sequences]


def snapshot(work, loss):
    return dict(loss=float(loss) if loss is not None else None,
                gradients={name: p.grad.detach().cpu() for name, p in work.model.named_parameters() if p.grad is not None},
                parameters={name: p.detach().cpu() for name, p in work.model.named_parameters()})


def compare(initial, actual):
    def difference(a, b):
        if a.keys() != b.keys():
            return dict(same_keys=False)
        norm = sum((a[k].float() - b[k].float()).square().sum().item() for k in a)
        baseline = sum(a[k].float().square().sum().item() for k in a)
        return dict(same_keys=True, relative_l2=math.sqrt(norm / max(baseline, 1e-24)),
                    max_abs=max(((a[k].float() - b[k].float()).abs().max().item() for k in a), default=0.))

    return dict(loss_abs=abs(initial["loss"] - actual["loss"]) if initial["loss"] is not None else None,
                gradients=difference(initial["gradients"], actual["gradients"]),
                parameters=difference(initial["parameters"], actual["parameters"]))


def measure(args, stage, variant, baseline):
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    started = perf_counter()
    work = Workload(args, stage, variant)
    try:
        return run_workload(args, stage, variant, baseline, work, started)
    finally:
        if work.input_batches is not None:
            work.input_batches.close()


def run_workload(args, stage, variant, baseline, work, started):
    torch.cuda.synchronize()
    setup = perf_counter() - started
    started = perf_counter()
    first = work.update()
    torch.cuda.synchronize()
    first_seconds = perf_counter() - started
    state = snapshot(work, first) if work.engine is None else None
    started = perf_counter()
    for _ in range(args.warmup - 1):
        work.update()
    torch.cuda.synchronize()
    warmup_seconds = perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    measured, total_ms = [], []
    for _ in range(args.repeats):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
        for event in events:
            event.record()
        torch.cuda.synchronize()
        begin = perf_counter()
        events[0].record()
        for event in events[1:]:
            work.update()
            event.record()
        torch.cuda.synchronize()
        ms = (perf_counter() - begin) * 1000 / args.steps
        total_ms.append(ms)
        measured.append(dict(wall_ms_per_step=ms, current_stream_span_ms=describe([
            a.elapsed_time(b) for a, b in zip(events, events[1:])])))
    average_ms = statistics.mean(total_ms)
    row = dict(stage=stage, variant=variant, status="measured", configured_attention=work.model.attention_backend,
               setup_seconds=setup, first_step_seconds=first_seconds, remaining_warmup_seconds=warmup_seconds,
               warmup=args.warmup, steps=args.steps, runs=measured, wall_ms_per_step=describe(total_ms),
               positions_per_step=work.positions, targets_per_step=work.targets, samples_per_step=work.samples,
               generated_per_step=work.generate, prefill_calls_per_step=work.prefills,
               tokens_s=1000 * work.positions / average_ms, supervised_tokens_s=1000 * work.targets / average_ms,
               samples_s=1000 * work.samples / average_ms, pairs_s=1000 * work.pairs / average_ms,
               generated_tokens_s=1000 * work.generate / average_ms, compiler=compiler_activity(),
               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(), **work.serialization)
    if work.graph:
        row["graph"] = dict(captured=work.graph.graph is not None, replays=work.graph.replays,
                            fallbacks=work.graph.fallbacks, last_fallback=work.graph.last_fallback_reason)
    if work.engine is not None:
        lengths = [len(sequence) for sequence in first]
        if lengths != [work.generate // work.samples] * work.samples:
            raise RuntimeError(f"generation changed requested workload: {lengths}")
        row["first_trajectory_sha256"] = sha256(json.dumps(first).encode()).hexdigest()
    elif first is not None:
        row["loss_first"] = float(first)
    if state is not None and baseline is not None and variant != "fp8":
        row["first_update_parity"] = compare(baseline, state)
    if args.profile_steps:
        trace = args.trace_dir / f"{stage}-{variant}.json"
        trace.parent.mkdir(parents=True, exist_ok=True)
        handles = [] if variant in ("graph", "inductor") else work.attach_modules()
        work.profile = True
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                with work.region("profile_window"):
                    for _ in range(args.profile_steps):
                        with work.region("step"):
                            work.update()
                    with work.region("synchronization"):
                        torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace))
        finally:
            for handle in handles:
                handle.remove()
        row["trace"] = str(trace)
        row["profile_steps"] = args.profile_steps
        row["profile"] = summarize(trace)
        row["profile"]["lm_head_position_counts"] = dict(work.projections)
        row["profile"]["cpu_operator_self_top20"] = [
            dict(name=e.key, calls=e.count, self_cpu_ms=e.self_cpu_time_total / 1000)
            for e in sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)
            if not e.key.startswith("audit.")
        ][:20]
    return row, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["base", "sft", "rl", "rlvr", "dpo", "cpt",
                                                      "distill", "rl-rollout", "rlvr-rollout"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--sequence", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--generated", type=int, default=16)
    parser.add_argument("--profile-steps", type=int, default=2)
    parser.add_argument("--trace-dir", type=Path, default=Path("outputs/performance_audit/traces"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.steps, args.repeats, args.warmup, args.layers) < 1 or args.profile_steps < 0 or
            args.sequence < 16 or args.sequence % 8 or args.width < 64 or args.width % 128 or
            not 0 < args.generated < args.sequence or args.vocab <= 16):
        parser.error("invalid counts or model dimensions")
    selected = []
    for case in args.cases:
        stage, separator, variant = case.partition(":")
        if stage not in CASES or (separator and variant not in CASES[stage]):
            parser.error(f"unknown case {case}")
        selected.extend((stage, name) for name in ((variant,) if separator else CASES[stage]))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("select one usable CUDA device via CUDA_VISIBLE_DEVICES")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    apply_precision_policy(resolve_precision_policy("cuda", "bfloat16"))
    report = dict(environment=environment(), scope="synthetic_stage_components_single_rank",
                  model=dict(sequence=args.sequence, width=args.width, layers=args.layers, vocab=args.vocab,
                             dtype="bfloat16", total_ranks=1, dropout=0., model_seed=202601, input_seed=17),
                  results=[])
    baselines = {}
    for stage, variant in dict.fromkeys(selected):
        key = (stage, "packed" if variant.startswith("packed") else "dense")
        try:
            row, state = measure(args, stage, variant, baselines.get(key))
            if variant == key[1]:
                baselines[key] = state
        except Exception as error:
            row = dict(stage=stage, variant=variant, status="blocked",
                       error=f"{type(error).__name__}: {error}")
        report["results"].append(row)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(stage, variant, row["status"], row.get("wall_ms_per_step", row.get("error")), flush=True)
    if not any(row["status"] == "measured" for row in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
