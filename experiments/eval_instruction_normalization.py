"""Offline ISN exact-match evaluation and CUDA-event/torch.profiler A/B/C measurements."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import statistics
import tempfile
import time

import torch

from data.zh_skills.instruction_normalization import broad_dataset, dataset, copy_row
from nanochat.checkpoint_manager import build_model
from nanochat.engine import Engine, KVCache
from nanochat.reasoning.gpu_two_stage import InstructionRuntime
from nanochat.reasoning.instruction_normalization import frame
from nanochat.common import resolve_precision_policy


def summary(values):
    ordered = sorted(values)
    mean = statistics.mean(values)
    def quantile(p):
        x = (len(ordered)-1)*p
        a = int(x)
        return ordered[a] + (ordered[min(a+1, len(ordered)-1)]-ordered[a])*(x-a)
    sd = statistics.stdev(values)
    return dict(mean=mean, sd=sd, cv=sd/mean if mean else None,
                p50=quantile(.50), p95=quantile(.95), p99=quantile(.99))


def profile_call(call):
    from unittest.mock import patch
    original = KVCache.__init__
    allocations = 0
    def init(cache, *args, **kwargs):
        nonlocal allocations
        allocations += 1
        original(cache, *args, **kwargs)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with patch.object(KVCache, "__init__", init), torch.profiler.profile(activities=activities) as prof:
        switch = None
        def observe(name):
            nonlocal switch
            if name == "understand_end":
                switch = torch.profiler.record_function("ISN phase switch")
                switch.__enter__()
            elif name == "execute_start" and switch is not None:
                switch.__exit__(None, None, None)
                switch = None
        try:
            call(observe)
        finally:
            if switch is not None:
                switch.__exit__(None, None, None)
        torch.cuda.current_stream().synchronize()
    with tempfile.TemporaryDirectory() as folder:
        trace = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    spans = [(e["ts"], e["ts"]+e["dur"], e["tid"]) for e in events if e.get("name") == "ISN phase switch"]
    correlations = {e["args"].get("correlation") for e in events if e.get("cat") == "cuda_runtime"
                    and any(start <= e["ts"] < end and thread == e["tid"] for start,end,thread in spans)}
    correlations.discard(None)
    counts = Counter()
    if spans:
        counts.update(switch_HtoD_bytes=0, switch_DtoH_bytes=0)
    for event in events:
        name, cat = event.get("name", ""), event.get("cat")
        if cat == "gpu_memcpy":
            for direction in ("HtoD", "DtoH"):
                if direction in name:
                    counts[direction+"_copies"] += 1
                    counts[direction+"_bytes"] += event["args"]["bytes"]
                    if event["args"].get("correlation") in correlations:
                        counts["switch_"+direction+"_bytes"] += event["args"]["bytes"]
        if cat == "cuda_runtime" and "Synchronize" in name:
            counts["sync_calls"] += 1
        if cat == "kernel":
            counts["gpu_kernels"] += 1
    return dict(counts, kv_allocations=allocations)


def bench(call, repeats, *, profile=True):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = {}
    for _ in range(repeats):
        marks, wall = {}, {}
        def record(name):
            wall[name] = time.perf_counter()
            marks[name] = torch.cuda.Event(enable_timing=True)
            marks[name].record()
        cpu_start = time.process_time()
        record("start")
        result = call(record)
        record("end")
        marks["end"].synchronize()
        def add(key, value):
            times.setdefault(key, []).append(value)
        add("cpu_ms", (time.process_time()-cpu_start)*1000)
        def elapsed(a,b):
            return marks[a].elapsed_time(marks[b])
        latency = elapsed("start", "end")
        add("latency_ms", latency)
        add("generated_content_tps", 1000*(result["execution_tokens"]+result["understanding_tokens"])/latency)
        for phase, key in (("understand","understanding_tokens"), ("execute","execution_tokens")):
            if phase+"_start" in marks and phase+"_first" in marks:
                add(phase+"_ttft_ms", elapsed(phase+"_start",phase+"_first"))
                # After first content token, the remaining predictions include the final EOS.
                if result["status"] == "finished" and result[key]:
                    add(phase+"_decode_tps", 1000*result[key]/elapsed(phase+"_first", phase+"_end"))
        if "execute_first" in marks:
            add("answer_ttft_ms", elapsed("start","execute_first"))
        if "understand_end" in marks and "execute_start" in marks:
            add("switch_ms", elapsed("understand_end","execute_start"))
            add("switch_wall_ms", 1000*(wall["execute_start"]-wall["understand_end"]))
    return dict(metrics={k: summary(v) for k,v in times.items()}, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                profiler=profile_call(call) if profile else None, result=result)


@torch.inference_mode()
def evaluate(args):
    device = torch.device("cuda")
    m,t,meta = build_model(args.checkpoint, args.step, device, "eval", attention_backend="sdpa",
                           precision_policy=resolve_precision_policy(device, "float32"))
    engine = Engine(m,t)
    modes = {name: InstructionRuntime(engine, "two-pass-"+name) for name in ("reference", "gpu-resident")}
    limits = dict(max_understanding_tokens=48, max_execution_tokens=48)
    def direct(prompt, observe=None):
        tokens = []
        if observe:
            observe("execute_start")
        for step in engine.generate_steps(t.render_next_turn(prompt), max_tokens=48, temperature=0, enable_tools=False):
            if observe and not tokens:
                observe("execute_first")
            if step.finish_reason[0] not in ("eos", "bos"):
                tokens.extend(step.token_ids)
        if observe:
            observe("execute_end")
        return dict(content=t.decode(tokens), execution_tokens=len(tokens), understanding_tokens=0,
                    status="finished" if step.finish_reason[0]=="eos" else "failed")

    question = "请把ABC复制给我"
    report = {"checkpoint_id":meta["checkpoint_id"], "step":args.step, "gpu":torch.cuda.get_device_name(),
              "torch":torch.__version__, "precision":"float32", "attention":"sdpa", "repeat":args.repeats}
    if args.measure != "accuracy":
        report["benchmark"] = {"direct":bench(lambda observe=None: direct(question, observe), args.repeats)}
        for name,runtime in modes.items():
            report["benchmark"][name] = bench(lambda observe=None: runtime.generate(question, observe=observe, **limits),
                                             args.repeats)
        for sampler in ("compile", "cuda-graph"):
            runtime = InstructionRuntime(engine, "two-pass-gpu-resident", sampler=sampler)
            report["benchmark"][sampler] = bench(lambda observe=None: runtime.generate(question, observe=observe, **limits),
                                                 args.repeats)
            if report["benchmark"][sampler]["result"] != report["benchmark"]["gpu-resident"]["result"]:
                raise ValueError(f"{sampler} sampling differs from eager")
        if args.length_sweep:
            report["length_sweep"] = []
            policy = engine.context_policy
            for cap in sorted({min(128, policy.runtime_max_len), policy.runtime_max_len}):
                engine.context_policy = replace(policy, runtime_max_len=cap)
                for length in (4, 8, 16, 32, 64, 128):
                    payload = ("Ab3中"*32)[:length-2]
                    prompt = "请把"+payload+"复制给我"
                    u = len(t.encode("复制"+payload)) + 1
                    b = min(next(n for n in (8,32,128,512) if n > len(t.encode(payload))), cap-5-u)
                    case = dict(context_limit=cap, expected_understanding_tokens=u-1,
                                understanding_budget=u, execution_budget=b)
                    if len(t.encode(prompt))+5+u > cap or b <= len(t.encode(payload)):
                        report["length_sweep"].append(dict(case, status="outside_context"))
                        continue
                    for mode,runtime in modes.items():
                        measured = bench(lambda observe=None: runtime.generate(
                            prompt, max_understanding_tokens=u, max_execution_tokens=b, observe=observe),
                            args.repeats, profile=False)
                        report["length_sweep"].append(dict(case, mode=mode, correct=measured["result"]["content"]==payload,
                                                           **measured))
            engine.context_policy = policy
    groups = {}
    if args.measure != "performance":
        corpus = meta.get("isn_experiment", {}).get("corpus")
        if args.blind_dir:
            from experiments.instruction_comparison.data import GROUPS, annotations
            groups = {name: annotations((args.blind_dir/(name+".jsonl")).read_bytes()) for name in GROUPS}
        elif corpus in ("broad", "baseline"):
            groups = (broad_dataset() if corpus=="broad" else dataset())[2]
        else:
            raise ValueError("Custom or unspecified training corpus: supply --blind-dir with explicit test groups")
        groups["examples"] = [copy_row(form, "ABC") for form in ("把{}复制给我","请把{}复制给我")]
    report["groups"] = {}
    p,s = frame(t,"execute")
    for group, rows in (groups.items() if args.measure != "performance" else ()):
        counts = Counter()
        outputs = []
        for row in rows:
            x = row["input"]
            trace = []
            def trajectory(meaning, answer):
                trace.append((meaning.tolist(), answer.tolist()))
            r = modes["gpu-resident"].generate(x, show_understanding=True, completed_trajectory=trajectory, **limits)
            ref = modes["reference"].generate(x, show_understanding=True, **limits)
            oracle, stop = modes["reference"]._reference("execute", p+t.encode(row["understanding"])+s, 48,
                                                         lambda: None, None)
            d = direct(x)
            counts["direct"] += d["status"]=="finished" and d["content"]==row["answer"]
            counts["understand"] += r.get("understanding")==row["understanding"]
            counts["execute_oracle"] += stop=="eos" and t.decode(oracle)==row["answer"]
            counts["end_to_end"] += r["status"]=="finished" and r["content"]==row["answer"]
            counts["reference_e2e"] += ref["status"]=="finished" and ref["content"]==row["answer"]
            counts["reference_agreement"] += {**ref,"gpu_resident":True}==r
            if trace:
                counts["completed_trajectories"] += 1
                counts["noncanonical_understanding"] += trace[0][0] != t.encode(r["understanding"])
            outputs.append(dict(annotation=row, actual=r, direct=d["content"]))
        report["groups"][group] = dict(total=len(rows), counts=dict(counts), outputs=outputs)
        print(group, counts, flush=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("step", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--measure", choices=("all","performance","accuracy"), default="all")
    parser.add_argument("--length-sweep", action="store_true")
    parser.add_argument("--blind-dir", type=Path, help="Directory containing five explicit blind group JSONL files")
    evaluate(parser.parse_args())
