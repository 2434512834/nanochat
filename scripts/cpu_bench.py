"""Compare CPU training candidates over a fixed, real-corpus packed batch stream."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
from time import perf_counter, process_time


CASES = {
    "B00": ("original", 0, 2, "model", 1),
    "B01": ("reference", 1, 2, "eager", 1),
    "B02": ("topology", -1, 2, "eager", 1),
    "B03": ("microbatch", -1, 4, "eager", 1),
    "B04": ("inductor", -1, 2, "model", 1),
    "B05": ("onednn_bf16", -1, 2, "eager", 1),
    "B06": ("native_bf16_sdpa", -1, 2, "native-bf16", 1),
    "B07": ("inductor_bf16", -1, 2, "model", 1),
    "B08": ("grouped_sdpa", -1, 2, "grouped", 1),
    "B09": ("inductor_ce", -1, 2, "ce", 1),
    "B10": ("prefetch_and_row_cache", 0, 0, "data", 1),
    "B11": ("gloo", -1, 2, "eager", 2),
    "B12": ("joint", -1, 4, "eager", 1),
}
NATIVE_BF16 = ("B05", "B06", "B07")
ROWS = 4
CONTEXT = 128


def batches(args, split, threads, **options):
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(args.tokenizer)
    kwargs = dict(split=split, device="cpu", data_dir=str(args.dataset), buffer_size=64,
                  independent_documents=True, tokenizer_threads=threads, shuffle_seed=42)
    kwargs.update(options)
    return tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, ROWS, CONTEXT, **kwargs)


def update_digest(digest, batch):
    for tensor in batch:
        digest.update(tensor.numpy().tobytes())


def prepare_tape(args):
    import torch
    from nanochat.tokenizer import RustBPETokenizer

    torch.set_num_threads(1)
    tape = {}
    for split, count in (("train", args.warmup + args.steps), ("val", 4)):
        stream = batches(args, split, 1)
        tape[split] = []
        for _, (x, y, _, documents) in zip(range(count), stream):
            tape[split].append((x.clone(), y.clone(), documents.clone()))
        stream.close()
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer)
    vocab = tokenizer.get_vocab_size()
    special = set(tokenizer.get_special_tokens())
    tape["vocab"] = vocab
    tape["bytes"] = torch.tensor([len(tokenizer.decode([index]).encode("utf-8"))
                                  if tokenizer.decode([index]) not in special else 0 for index in range(vocab)])
    tape["initial_weights"] = make_model(vocab, "float32").state_dict()
    torch.save(tape, args.output / "tape.pt")
    digest = hashlib.sha256()
    for batch in tape["train"]:
        update_digest(digest, batch)
    return digest.hexdigest()


def make_model(vocab, compute):
    import torch

    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(42)
    config = GPTConfig(sequence_len=CONTEXT, vocab_size=vocab, n_embd=128, n_layer=2, n_head=4, n_kv_head=2,
                       window_pattern="L", ffn_activation="swiglu", ffn_hidden_dim=352,
                       embedding_precision="C", compute_dtype=compute)
    model = GPT(config)
    model.init_weights()
    return model


def quantile95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def compare_update(record, artifact, reference):
    import torch

    candidate = torch.load(artifact, weights_only=True)
    for metric in ("gradient", "delta"):
        if candidate[metric] is not None:
            expected = reference[metric].double()
            record[f"{metric}_relative_l2"] = float((candidate[metric].double() - expected).norm() / expected.norm())


def select_joint(rows, repeats, threads, micro):
    baseline = [row for row in rows if row["case"] == "B01"]
    if len(baseline) < repeats or "gradient_relative_l2" not in baseline[0]:
        return threads, micro, "eager"
    baseline_bpb = statistics.median(row["validation_bpb"] for row in baseline)
    groups = {}
    for row in rows:
        if row["case"] in ("B01", "B02", "B03", "B04", "B08", "B09"):
            key = row["case"], row["threads_per_rank"], row["microbatch"], row["mode"]
            groups.setdefault(key, []).append(row)
    qualified = {
        config: statistics.median(row["valid_tokens_s"] for row in trials)
        for config, trials in groups.items()
        if len(trials) == repeats and all(
            abs(row["validation_bpb"] - baseline_bpb) <= 1e-4 and row["gradient_relative_l2"] <= 1e-4
            and row["delta_relative_l2"] <= 1e-4 for row in trials)
    }
    if not qualified:
        return threads, micro, "eager"
    _, threads, micro, mode = max(qualified, key=qualified.get)
    return threads, micro, mode


def data_trial(args):
    import torch
    from nanochat import prefetch
    from nanochat.tokenizer import RustBPETokenizer

    torch.set_num_threads(1)
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer)
    report = {}
    token_cache = args.trial_output.parent / (args.trial_output.stem + "-token-cache")
    for arm in ("load", "row_cache", "token_cache_cold", "token_cache_warm", "prefetch"):
        if arm == "prefetch" and not prefetch.SUPPORTED:
            report[arm] = {"status": "BLOCKED", "reason": "Linux memfd/eventfd unavailable"}
            continue
        if arm == "prefetch":
            stream = prefetch.prefetch(
                tokenizer, ROWS, CONTEXT, split="train", device="cpu", data_dir=str(args.dataset),
                buffer_size=64, tokenizer_threads=1, independent_documents=True, shuffle_seed=42,
                row_group_cache_bytes=32 * 2**20, batches=args.steps + args.warmup, capacity=16 * 2**20, slots=4)
        else:
            stream = batches(args, "train", 1, row_group_cache_bytes=32 * 2**20 if arm == "row_cache" else 0,
                             tokenized_cache_dir=str(token_cache) if arm.startswith("token_cache") else None)
        timings, digest = [], hashlib.sha256()
        try:
            for _ in range(args.steps + args.warmup):
                start = perf_counter()
                x, y, _, docs = next(stream)
                timings.append(perf_counter() - start)
                update_digest(digest, (x, y, docs))
        finally:
            stream.close()
        times = timings[args.warmup:]
        report[arm] = {"status": "PASS", "digest": digest.hexdigest(), "first_batch_s": timings[0],
                       "steady_input_tokens_per_s": args.steps * ROWS * CONTEXT / sum(times),
                       "data_wait_p50_s": statistics.median(times), "data_wait_p95_s": quantile95(times)}
    if len({row["digest"] for row in report.values() if row["status"] == "PASS"}) != 1:
        raise RuntimeError("CPU cache or prefetch changed the packed training stream")
    return report


def adamw_trial(model):
    import torch

    from nanochat.optim import MuonAdamW

    sizes = [model.config.n_embd, model.config.n_embd, model.config.n_embd * model.config.vocab_size]
    generator = torch.Generator().manual_seed(841)
    weights = [torch.randn(size, generator=generator) for size in sizes]
    gradients = [torch.randn(size, generator=generator) for size in sizes]
    settings = dict(lr=0.001, betas=(0.8, 0.95), eps=1e-8, weight_decay=0.01)
    reference = None
    result = {}
    for label in ("nanochat", "foreach", "fused"):
        params = [torch.nn.Parameter(weight.clone()) for weight in weights]
        if label == "nanochat":
            optimizer = MuonAdamW([dict(settings, params=params, kind="adamw")])
        else:
            optimizer = torch.optim.AdamW(params, **settings, foreach=label == "foreach", fused=label == "fused")
        for param, grad in zip(params, gradients, strict=True):
            param.grad = grad.clone()
        try:
            times = []
            for _ in range(12):
                start = perf_counter()
                optimizer.step()
                times.append(perf_counter() - start)
        except (RuntimeError, NotImplementedError) as error:
            result[label] = {"status": "BLOCKED", "reason": str(error)}
            continue
        tensors = [torch.cat([p.detach() - old for p, old in zip(params, weights, strict=True)])]
        for key in ("exp_avg", "exp_avg_sq"):
            tensors.append(torch.cat([optimizer.state[p][key] for p in params]))
        if label == "nanochat":
            reference = tensors
        errors = {name: float((actual.double() - expected).norm() / expected.double().norm())
                  for name, actual, expected in zip(("delta", "first_moment", "second_moment"), tensors, reference)}
        result[label] = {"status": "PASS", "step_p50_s": statistics.median(times[2:]), "relative_l2": errors,
                         "update_steps": [int(optimizer.state[p]["step"]) for p in params]}
    return result


def train_trial(args, case):
    import torch
    import torch.distributed as dist
    from torch._dynamo.utils import compile_times, counters

    from nanochat.common import apply_precision_policy, resolve_precision_policy
    from nanochat.gpt_compile import compile_gpt, compile_isolated
    from nanochat.training_config import base_batch_lr_scale
    from nanochat.training_routes.decay import base_muon_momentum
    from nanochat.training_routes.lr_schedule import optimizer_lr_multiplier

    label, _, micro, mode, _ = CASES[case]
    ranks = args.trial_ranks
    threads = args.trial_threads
    rank = int(os.environ.get("RANK", "0"))
    if args.trial_micro:
        micro = args.trial_micro
    if args.trial_mode:
        mode = args.trial_mode
    if args.trial_cpus and hasattr(os, "sched_setaffinity"):
        cpus = tuple(map(int, args.trial_cpus.split(",")))
        os.sched_setaffinity(0, cpus[rank * threads:(rank + 1) * threads])
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    mixed = case in NATIVE_BF16
    compute = "bfloat16" if mixed else "float32"
    precision_options = {"cpu_bf16": True} if mixed else {"strict_fp32": True}
    apply_precision_policy(resolve_precision_policy("cpu", compute, **precision_options))
    if case != "B00":
        from nanochat.cpu_profiles.runtime import apply_strict_cpu_matmul

        apply_strict_cpu_matmul()
    if ranks > 1:
        dist.init_process_group("gloo")
    cpu_start, wall_start = process_time(), perf_counter()
    tape = torch.load(args.output / "tape.pt", weights_only=True)
    model = make_model(tape["vocab"], compute)
    model.load_state_dict(tape["initial_weights"], strict=True)
    config = model.config
    model.configure_attention_backend(torch.device("cpu"), "sdpa", packed=True)
    if mixed:
        model.cpu_fp32_optimizer = True
        model.lm_head.fp32_cpu_backward = True
    forward_model = model
    if mode == "model":
        forward_model = compile_gpt(model, dynamic=False)
    elif mode == "ce":
        model._projected_ce = compile_isolated(model._projected_ce, dynamic=False)
    elif mode in ("grouped", "native-bf16"):
        from dataclasses import replace

        if mode == "native-bf16":
            from nanochat.cpu_profiles.probes import admit_native_attention

            admit_native_attention(config.n_head, config.n_kv_head, config.attention_head_dim)
        model._attention_backend = replace(model._attention_backend, cpu_attention=mode)
    lr_scale = base_batch_lr_scale(ROWS * CONTEXT)
    optimizer = model.setup_optimizer(unembedding_lr=0.008 * lr_scale, embedding_lr=0.3 * lr_scale,
                                      matrix_lr=0.02 * lr_scale, scalar_lr=0.5 * lr_scale)
    optimizer.sum_gradients = True
    total_rows = ROWS // ranks
    selection = slice(rank * total_rows, (rank + 1) * total_rows)
    if ranks > 1:
        dist.barrier()
    timings = []
    initial = torch.cat([value.detach().flatten() for value in model.parameters()])
    initial_sha256 = hashlib.sha256(initial.numpy().tobytes()).hexdigest()
    last_snapshot = None
    for step, batch in enumerate(tape["train"]):
        start = perf_counter()
        x, y, docs = (value[selection] for value in batch)
        count = int((batch[1] != -1).sum())
        loss_sum = torch.zeros(())
        data = perf_counter() - start
        forward = backward = 0.0
        for X, Y, D in zip(x.split(micro), y.split(micro), docs.split(micro), strict=True):
            tick = perf_counter()
            loss = forward_model(X, Y, document_ids=D, loss_reduction="sum")
            loss_sum += loss.detach()
            forward += perf_counter() - tick
            tick = perf_counter()
            (loss / count).backward()
            backward += perf_counter() - tick
        capture = 0.0
        if step == len(tape["train"]) - 1 and ranks == 1:
            tick = perf_counter()
            last_snapshot = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                                       for p in model.parameters()])
            capture = perf_counter() - tick
        tick = perf_counter()
        horizon = len(tape["train"])
        lrm = optimizer_lr_multiplier(step, horizon, min(2, horizon - 1), 0.5, 0.1)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = base_muon_momentum(step, horizon, 0.5)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optim = perf_counter() - tick
        if ranks > 1:
            dist.all_reduce(loss_sum)
        timings.append({"step_s": perf_counter() - start - capture, "forward_s": forward, "backward_s": backward,
                        "optimizer_s": optim, "data_s": data, "valid": count, "loss": float(loss_sum) / count,
                        "compiled_graphs": counters["stats"]["unique_graphs"]})
    training_s = perf_counter() - wall_start
    cpu_s = process_time() - cpu_start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    ranks_cpu = torch.tensor([cpu_s])
    ranks_rss = torch.tensor([peak_rss])
    if ranks > 1:
        dist.all_reduce(ranks_cpu)
        dist.all_reduce(ranks_rss)
    if rank == 0:
        phases, durations = compile_times(repr="csv", aggregate=True)
        graph_count = counters["stats"]["unique_graphs"]
        graph_breaks = sum(counters["graph_break"].values())
        model.eval()
        with torch.no_grad():
            nats = sum(float(model(x, y, document_ids=docs, loss_reduction="sum")) for x, y, docs in tape["val"])
            num_bytes = sum(int(tape["bytes"][y[y != -1]].sum()) for _, y, _ in tape["val"])
        weights = torch.cat([value.detach().flatten() for value in model.parameters()])
        val_bpb = nats / (math.log(2) * num_bytes)
        if not (math.isfinite(val_bpb) and torch.isfinite(weights).all()):
            raise RuntimeError("Non-finite CPU training result")
        torch.save({"gradient": last_snapshot, "delta": weights - initial}, args.trial_output.with_suffix(".pt"))
        steps = timings[args.warmup:]
        times = [row["step_s"] for row in steps]
        record = {
            "status": "PASS", "case": case, "label": label, "threads_per_rank": threads, "ranks": ranks,
            "mode": mode, "microbatch": micro, "parameters": len(weights), "training_s": training_s,
            "compute_dtype": compute, "initial_weights_sha256": initial_sha256,
            "base_batch_lr_scale": lr_scale,
            "cpu_busy_cores": ranks_cpu.item() / training_s, "sum_of_rank_peak_rss_bytes": ranks_rss.item(),
            "valid_tokens_s": sum(row["valid"] for row in steps) / sum(times),
            "input_tokens_s": args.steps * ROWS * CONTEXT / sum(times),
            "p50_s": statistics.median(times), "p95_s": quantile95(times), "validation_bpb": val_bpb,
            "first_update_s": timings[0]["step_s"], "warmup_s": sum(row["step_s"] for row in timings[:args.warmup]),
            "graph_count": graph_count, "graph_breaks": graph_breaks,
            "steady_specializations": graph_count - timings[args.warmup - 1]["compiled_graphs"],
            "compiler_pass_seconds": dict(zip(phases, durations, strict=True)),
            "steps": timings,
        }
        if case == "B09":
            record["isolated_adamw_probe"] = adamw_trial(model)
        args.trial_output.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    if ranks > 1:
        dist.destroy_process_group()


def run_worker(args, case, path, *, threads=1, cpus=(), mode=None, micro=None, ranks=1):
    _, _, _, default_mode, _ = CASES[case]
    command = [sys.executable]
    if ranks > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={ranks}"]
    command += [str(Path(__file__).resolve()), "--dataset", str(args.dataset), "--tokenizer", str(args.tokenizer),
                "--output", str(args.output), "--steps", str(args.steps), "--warmup", str(args.warmup),
                "--worker", case, "--trial-output", str(path), "--trial-threads", str(threads),
                "--trial-ranks", str(ranks)]
    if cpus:
        command += ["--trial-cpus", ",".join(map(str, cpus))]
    if mode:
        command += ["--trial-mode", mode]
    if micro:
        command += ["--trial-micro", str(micro)]
    source = args.original_source if case == "B00" else Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(source), "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1",
           "RAYON_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE", "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    env.pop("TORCHDYNAMO_DISABLE", None)
    if default_mode in ("model", "ce") or mode in ("model", "ce"):
        env["TORCHINDUCTOR_CACHE_DIR"] = str(args.output / (path.stem + "-inductor") if args.cold_compile
                                             else args.output / "inductor-cache")
    print(f"CPU benchmark {path.stem}", flush=True)
    start = perf_counter()
    with path.with_suffix(".log").open("w") as stream:
        completed = subprocess.run(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
    e2e = perf_counter() - start
    if not path.exists() or completed.returncode != 0:
        return {"status": "FAIL", "case": case, "exit_code": completed.returncode, "error_log": str(path.with_suffix(".log"))}
    return {**json.loads(path.read_text()), "process_wall_s": e2e, "artifact": str(path.with_suffix(".pt"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "tokenizer", "output", "original-source"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).expanduser().resolve(),
                            required=name != "original-source")
    parser.add_argument("--steps", default=16, type=int, help="Steady updates per repetition")
    parser.add_argument("--warmup", default=5, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=tuple(CASES))
    parser.add_argument("--cold-compile", action="store_true", help="Use a fresh Inductor cache per repetition")
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--trial-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--trial-threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--trial-ranks", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--trial-cpus", help=argparse.SUPPRESS)
    parser.add_argument("--trial-mode", help=argparse.SUPPRESS)
    parser.add_argument("--trial-micro", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.worker == "B10":
            args.trial_output.write_text(json.dumps(data_trial(args), indent=2) + "\n")
        else:
            train_trial(args, args.worker)
        return
    if min(args.steps, args.warmup, args.repeats) < 1 or ("B00" in args.cases and not args.original_source):
        parser.error("Positive lengths and repeats are required, and B00 requires the original source checkout")
    args.output.mkdir(parents=True, exist_ok=True)
    from nanochat.cpu_profiles.hardware import detect

    host = detect()
    physical = min(len(host.cores), host.thread_budget)
    tape_hash = prepare_tape(args)
    report = {"host": host.as_dict(), "tape_sha256": tape_hash, "global_rows": ROWS, "context": CONTEXT,
              "steps": args.steps, "warmup": args.warmup, "repeats": args.repeats, "cases": {}}
    rows = []
    topology_threads = min(physical, 3)
    selected_micro = 2
    reference = None
    fields = ("case", "label", "status", "threads_per_rank", "ranks", "microbatch", "mode", "valid_tokens_s",
              "input_tokens_s", "p50_s", "p95_s", "validation_bpb", "sum_of_rank_peak_rss_bytes", "first_update_s",
              "warmup_s", "process_wall_s", "graph_count", "graph_breaks", "steady_specializations",
              "cpu_busy_cores", "delta_relative_l2",
              "gradient_relative_l2")
    for case in sorted(set(args.cases)):
        if case in NATIVE_BF16 and not host.native_bf16:
            report["cases"][case] = {"status": "BLOCKED", "reason": "Host has no visible native BF16 ISA"}
            continue
        label, requested, micro, mode, ranks = CASES[case]
        if ranks > physical:
            report["cases"][case] = {"status": "BLOCKED", "reason": "Insufficient physical cores"}
            continue
        chosen = topology_threads if requested < 0 else requested
        settings = [(chosen, micro, mode, ranks)]
        if case == "B00":
            settings = [(physical, micro, mode, ranks)]
        if case == "B02":
            settings = [(threads, micro, mode, ranks)
                        for threads in sorted({1, topology_threads, physical, host.thread_budget})]
        if case == "B03":
            settings = [(chosen, size, mode, ranks) for size in (1, 2, 4)]
        if case == "B11":
            settings = [(chosen, micro, mode, ranks)]
            if physical >= 4:
                settings.append((max(1, chosen // 4), 1, mode, 4))
        if case == "B12":
            threads, micro, mode = select_joint(rows, args.repeats, chosen, selected_micro)
            settings = [(threads, micro, mode, ranks)]
        trials = []
        for threads, micro, mode, ranks in settings:
            threads = min(max(threads, 1), host.thread_budget // ranks)
            for repetition in range(args.repeats):
                rank_tag = f"-r{ranks}" if ranks > 1 else ""
                target = args.output / f"{case}{rank_tag}-t{threads}-m{micro}-{repetition + 1}.json"
                record = run_worker(args, case, target, threads=threads,
                                    cpus=host.spread if case not in ("B00", "B01", "B10") else (),
                                    mode=mode if case != "B10" else None, micro=micro, ranks=ranks)
                if case != "B10" and record.get("status") == "PASS":
                    if case == "B01" and reference is None:
                        import torch

                        reference = torch.load(record["artifact"], weights_only=True)
                        for earlier in rows:
                            compare_update(earlier, earlier["artifact"], reference)
                    if reference is not None:
                        compare_update(record, record["artifact"], reference)
                    rows.append(record)
                trials.append(record)
            if case == "B02" and all(row["status"] == "PASS" for row in trials[-args.repeats:]):
                contenders = trials[-args.repeats:]
                baseline = [row for row in trials if row.get("threads_per_rank") == topology_threads]
                if not baseline or statistics.median(row["valid_tokens_s"] for row in contenders) > statistics.median(
                        row["valid_tokens_s"] for row in baseline):
                    topology_threads = threads
            if case == "B03" and all(row["status"] == "PASS" for row in trials[-args.repeats:]):
                baseline = [row for row in trials if row.get("microbatch") == selected_micro]
                contenders = trials[-args.repeats:]
                if not baseline or statistics.median(row["valid_tokens_s"] for row in contenders) > statistics.median(
                        row["valid_tokens_s"] for row in baseline):
                    selected_micro = micro
        report["cases"][case] = {"label": label, "trials": trials,
                                 "status": "FAIL" if any(row.get("status") == "FAIL" for row in trials) else "PASS"}
        (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
