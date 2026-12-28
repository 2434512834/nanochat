"""Full-step attention A/B with CUDA Event stage timing."""
import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.attention import RECURRENT, VENDORS
from nanochat.attention_report import profile_attention_call
from scripts.bench_attention import build_case


def publish_report(path, report):
    """Publish each completed outcome without replacing it with a partial JSON file."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def numerical_failure(model, loss, step, *, after_update=False):
    if not after_update and not torch.isfinite(loss).all().item():
        return {"field": "loss", "step": step}
    for name, parameter in model.named_parameters():
        value = parameter if after_update else parameter.grad
        if value is not None and not torch.isfinite(value).all().item():
            return {"field": "parameter" if after_update else "gradient", "name": name, "step": step}
    return None


def validate_timings(losses, samples, wall_ms):
    for step, loss in enumerate(losses, 1):
        if not math.isfinite(loss):
            return {"field": "loss", "step": step}
    for step, row in enumerate(samples, 1):
        if not all(math.isfinite(value) and value >= 0 for value in row) or sum(row) <= 0:
            return {"field": "cuda_event_ms", "step": step}
    if not math.isfinite(wall_ms) or wall_ms <= 0 or not math.isfinite(4096000 / wall_ms):
        return {"field": "wall_step_ms"}
    return None


def safe_result(row):
    invalid = []

    def clean(value, field):
        if type(value) is float and not math.isfinite(value):
            invalid.append(field)
            return None
        if isinstance(value, dict):
            return {key: clean(child, f"{field}.{key}" if field else key) for key, child in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(child, f"{field}[{i}]") for i, child in enumerate(value)]
        return value

    result = clean(row, "")
    invalid += [flag for flag in ("loss_finite", "gradients_finite", "parameters_finite")
                if result.get(flag) is False]
    if invalid:
        result.update(status="FAIL", failure=result.get("failure") or {"field": invalid[0]},
                      invalid_fields=invalid, tokens_s=None)
    return result


def run(name, optimized, warmup, steps, *, dense_backend=None):
    gc.collect()
    torch.cuda.empty_cache()
    model, tokens, _, base = build_case(name, 2048)
    name = base["name"]
    backend = "sdpa"
    if name in ("mha", "gqa-2", "gqa-4", "mla"):
        backend = dense_backend or "fa2"
        if model.configure_attention_backend("cuda", backend) != backend:
            raise ValueError(f"Could not execute requested attention backend {backend}")
    elif optimized:
        backend = "fla" if name in (*RECURRENT, "gdn+qsa") else "torch"
        for block in model.transformer.h:
            block.attn.full_sequence_backend = backend
            block.attn.local_4060_kernels = True

    with torch.no_grad():
        execution = profile_attention_call(
            model, lambda: model(tokens[:, :2048], targets=tokens[:, 1:2049]), requested=backend,
        )
    def make_optimizer():
        return mixed_optimizer(model, lr=3e-4)

    opt = make_optimizer()

    def step(events=None, inspect_step=None):
        opt.zero_grad(set_to_none=True)
        if events: events[0].record()
        loss = model(tokens[:, :2048], targets=tokens[:, 1:2049])
        if events: events[1].record()
        loss.backward()
        if events: events[2].record()
        if inspect_step is not None and (failure := numerical_failure(model, loss, inspect_step)):
            return failure
        opt.step()
        if events: events[3].record()
        if inspect_step is not None:
            return numerical_failure(model, loss, inspect_step, after_update=True)
        return loss.detach()

    initial = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    rng = torch.get_rng_state(), torch.cuda.get_rng_state(model.get_device())
    for index in range(1, warmup + steps + 1):
        failure = step(inspect_step=index)
        if failure:
            return dict(**base, optimized=optimized, status="FAIL", failure=failure, tokens_s=None,
                        validation_steps=index, loss_first=None, loss_last=None)
    model.load_state_dict(initial)
    del initial
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1], model.get_device())
    opt = make_optimizer()
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples=[]
    losses=[]
    wall_start=time.perf_counter()
    for _ in range(steps):
        events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        loss=step(events)
        events[-1].synchronize()
        samples.append([events[i].elapsed_time(events[i+1]) for i in range(3)])
        losses.append(float(loss))
    wall_ms=(time.perf_counter()-wall_start)*1000/steps
    if failure := validate_timings(losses, samples, wall_ms):
        return dict(**base, optimized=optimized, status="FAIL", failure=failure,
                    tokens_s=None, loss_first=None, loss_last=None)
    if failure := numerical_failure(model, loss, steps, after_update=True):
        return dict(**base, optimized=optimized, status="FAIL", failure=failure,
                    tokens_s=None, loss_first=None, loss_last=None)
    if failure := numerical_failure(model, loss, steps):
        return dict(**base, optimized=optimized, status="FAIL", failure=failure,
                    tokens_s=None, loss_first=None, loss_last=None)
    columns=list(zip(*samples))
    gpu_steps=[sum(x) for x in samples]
    return dict(**base, optimized=optimized, backend=backend, warmup=warmup, steps=steps,
                timing_scope="synthetic_complete_optimizer_update", optimizer="muon+adamw",
                status="PASS", validation_steps=warmup+steps, execution=execution,
                stage=dict(forward_ms=statistics.median(columns[0]),
                           backward_ms=statistics.median(columns[1]), reduction_ms=0.,
                           optimizer_ms=statistics.median(columns[2])),
                gpu_step_ms=statistics.median(gpu_steps), wall_step_ms=wall_ms,
                tokens_s=4096000/wall_ms, samples_gpu_ms=gpu_steps,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                loss_first=losses[0], loss_last=losses[-1],
                loss_finite=all(math.isfinite(x) for x in losses),
                gradients_finite=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
                parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--warmup",type=int,default=10)
    parser.add_argument("--steps",type=int,default=30)
    parser.add_argument("--names", nargs="+", choices=("mha","gqa-2","gqa-4","mla",*VENDORS))
    parser.add_argument("--gqa2-backends", nargs="+", choices=("sdpa", "fa2", "fa3"),
                        help="Measure identical GQA-2 workloads with the named backends")
    parser.add_argument("--out",type=Path,default=Path("outputs/attention_performance_report.json"))
    args=parser.parse_args()
    if args.warmup<10 or args.steps<30:
        parser.error("Requires at least 10 warmup and 30 measured steps")
    names=args.names or ("mha","gqa-2","gqa-4","mla",*VENDORS)
    if args.gqa2_backends and "gqa-2" not in names:
        parser.error("--gqa2-backends requires gqa-2 in the selected names")
    if args.gqa2_backends and len(set(args.gqa2_backends)) != len(args.gqa2_backends):
        parser.error("--gqa2-backends requires unique backends")
    if args.out.exists():
        parser.error("Choose a fresh output report")
    report=dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                torch=torch.__version__,cuda=torch.version.cuda,
                batch=2,sequence=2048,layers=4,width=512,vocab=8192,rows=[])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for name in names:
        reference = None
        cases = ([(True, backend) for backend in args.gqa2_backends]
                 if name == "gqa-2" and args.gqa2_backends
                 else [(optimized, None) for optimized in ((False, True) if name in VENDORS else (True,))])
        for optimized, backend in cases:
            try:
                if not torch.cuda.is_available():
                    row = dict(name=name, optimized=optimized, status="BLOCKED", reason="CUDA unavailable")
                else:
                    row=run(name,optimized,args.warmup,args.steps, **({"dense_backend": backend} if backend else {}))
            except Exception as error:
                row=dict(name=name,optimized=optimized,status="BLOCKED",
                         reason=f"{type(error).__name__}: {error}")
            row["requested_dense_backend"] = backend
            row = safe_result(row)
            if row["status"] == "PASS":
                observed = [(layer["operators"], layer["recurrent"], layer["qsa"])
                            for layer in row["execution"]["layers"]]
                if optimized:
                    row["path_change_observed"] = reference is not None and reference != observed
                    row["eligible_for_speedup"] = row["path_change_observed"]
                    row["comparison"] = ("A/B" if row["path_change_observed"] else
                                         "A/A" if reference is not None else "standalone")
                else:
                    reference = observed
            report["rows"].append(row)
            publish_report(args.out, report)
            print(name,optimized,round(row.get("tokens_s") or 0),row["status"],flush=True)


if __name__=="__main__":
    main()
