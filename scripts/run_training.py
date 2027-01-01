"""Launch native training and run project checks in the current Python environment."""

import argparse
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
TRAINERS = {"base": "scripts.base_train", "sft": "scripts.chat_sft", "rl": "scripts.chat_rl"}
GIB = 1024**3


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def command(module, ranks=1):
    if ranks == 1:
        return [sys.executable, "-m", module]
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={ranks}",
        "--module",
        module,
    ]


def cuda_devices(family, ranks):
    import torch
    from nanochat.gpu_profiles import detect

    visible = torch.cuda.device_count()
    if ranks > visible:
        raise ValueError(f"Requested {ranks} GPU(s), found {visible} visible CUDA devices")
    if ranks > 1 and not torch.distributed.is_nccl_available():
        raise ValueError("Multi-GPU CUDA training requires NCCL")
    devices = []
    for index in range(ranks):
        props = torch.cuda.get_device_properties(index)
        sm = (props.major, props.minor)
        request = "auto" if family == "consumer" else family
        detect.resolve(request, props.name, sm)
        if family == "consumer":
            name = detect.normalize(props.name)
            if not (name[:1].isdigit() or name.startswith("titan ")):
                raise ValueError(f"Expected a consumer GPU, got {props.name}")
        with torch.cuda.device(index):
            bf16 = sm >= (8, 0) and torch.cuda.is_bf16_supported(including_emulation=False)
        devices.append(dict(name=props.name, memory_bytes=props.total_memory, capability=sm, bf16=bf16))
    return devices


def automatic_batch(devices, context, requested_total):
    """Start conservatively and constrain the per-rank batch by the longest sequence."""
    memory = min(device["memory_bytes"] for device in devices)
    batch = 4 if memory >= 32 * GIB else 2 if memory >= 15 * GIB else 1
    while batch > 1 and (
        batch * context > 4096
        or (requested_total and requested_total > 0 and requested_total % (batch * context * len(devices)))
    ):
        batch //= 2
    return batch


def trainer_args(mode, forwarded, devices, accumulation):
    from nanochat.data_profile import parse_data_profile
    from scripts.training_cli import base_parser, sft_parser

    parser = base_parser() if mode == "base" else sft_parser()
    explicit = set()
    args = parse_data_profile(parser, mode, forwarded, provided=explicit)
    if args.device_type not in ("", "cuda"):
        raise ValueError("The GPU entry requires --device-type=cuda")
    resume = args.resume or (args.resume_from_step >= 0 if mode == "base" else args.resume_step is not None)
    if resume:
        if accumulation is not None:
            raise ValueError("Use the saved global batch or the trainer's resume options")
        return [*forwarded, "--device-type=cuda"]
    if accumulation is not None and args.total_batch_size is not None:
        raise ValueError("Choose --accumulation-steps or --total-batch-size")
    context = args.max_seq_len
    batch = args.device_batch_size
    resolved = ["--device-type=cuda"]
    if "--device-batch-size" not in explicit:
        batch = automatic_batch(devices, context or 4096, args.total_batch_size)
        resolved.append(f"--device-batch-size={batch}")
    if args.compute_dtype is None:
        bf16 = not args.strict_fp32 and args.fp32_matmul_mode is None and all(device["bf16"] for device in devices)
        dtype = "bfloat16" if bf16 else "float32"
        resolved.append(f"--compute-dtype={dtype}")
    if accumulation is not None and context is None:
        raise ValueError("--accumulation-steps requires --max-seq-len or a data profile for SFT")
    if mode == "sft" and args.total_batch_size is not None and args.total_batch_size <= 0:
        raise ValueError("SFT --total-batch-size must be positive")
    if context is not None:
        from nanochat.training_config import accumulation_plan

        total = args.total_batch_size
        if total is None:
            count = accumulation if accumulation is not None else (4 if mode == "base" else 1)
            total = batch * context * len(devices) * count
            resolved.append(f"--total-batch-size={total}")
        if total != -1:
            accumulation_plan(total, batch, context, len(devices))
    return [*forwarded, *resolved]


def run_curriculum(family, forwarded):
    from eval.promotion import GateRejected
    from scripts.launch_text import main as launch

    if family == "consumer":
        # The 3090 has its own historical curriculum.
        from nanochat.gpu_profiles import detect

        selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        selector.add_argument("--gpu-model", type=detect.normalize, default="auto")
        selector.add_argument("--run", action="store_true")
        options, _ = selector.parse_known_args(forwarded)
        model = options.gpu_model
        if options.run and not {"-h", "--help"}.intersection(forwarded):
            device = cuda_devices(family, 1)[0]
            profile = detect.resolve("auto", device["name"], device["capability"])
            model = profile.name if profile is not None else "auto"
        family = "3090" if model == "3090" else "rtx"
    try:
        return launch([family, *forwarded])
    except GateRejected as error:
        raise ValueError(f"Training stopped at a quality gate. {error}") from error


def gpu(args, forwarded):
    mode = args.mode
    auxiliary = mode in ("curriculum", "dense", "bench")
    if auxiliary and (args.gpus != 1 or args.accumulation_steps is not None or args.dry_run):
        raise ValueError(f"{mode} takes its own options after --")
    if args.accumulation_steps is not None and mode not in ("base", "sft"):
        raise ValueError("--accumulation-steps is only available for base and sft")
    if args.dry_run and mode not in TRAINERS:
        raise ValueError("--dry-run is only available for base, sft and rl")
    if mode == "check" and forwarded:
        raise ValueError("check does not accept trainer options")
    help_requested = "-h" in forwarded or "--help" in forwarded
    if mode == "curriculum":
        if args.family not in {"a100", "a800", "consumer"}:
            raise ValueError("The curriculum recipes require a100, a800 or consumer")
        return run_curriculum(args.family, forwarded)
    if mode == "bench":
        if args.family not in {"a100", "a800"}:
            raise ValueError("Use scripts.bench_gpu_ablation or scripts.frontier_capacity for consumer GPUs")
        return os.execv(sys.executable, [*command("scripts.ampere_bench"), args.family, *forwarded])
    if help_requested and mode in TRAINERS:
        return os.execv(sys.executable, [*command(TRAINERS[mode]), "--help"])
    if help_requested and mode == "dense":
        return os.execv(sys.executable, [*command("scripts.dense_campaign"), "--help"])
    if any(var in os.environ for var in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        raise ValueError("Run the launcher outside torchrun")
    if mode == "rl":
        selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        selector.add_argument("--device-type", choices=("", "cuda"))
        selector.parse_known_args(forwarded)

    devices = cuda_devices(args.family, args.gpus)
    if mode == "check":
        print(json.dumps(devices, indent=2))
        return 0
    if mode == "dense":
        return os.execv(sys.executable, [*command("scripts.dense_campaign"), *forwarded])
    if mode == "rl":
        flags = ["--require-explicit-source", *forwarded, "--device-type=cuda"]
    else:
        flags = trainer_args(mode, forwarded, devices, args.accumulation_steps)
    argv = [*command(TRAINERS[mode], args.gpus), *flags]
    if args.dry_run:
        result = {"devices": devices, "command": argv}
        if mode in {"base", "sft"}:
            from nanochat.data_profile import parse_data_profile
            from scripts.training_cli import base_parser, sft_parser

            parser = base_parser() if mode == "base" else sft_parser()
            result["trainer_options"] = vars(parse_data_profile(parser, mode, flags))
        print(json.dumps(result, indent=2, default=os.fspath))
        return 0
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.execv(sys.executable, argv)


def cpu(args, forwarded):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--cpu-threads", type=positive, default=args.threads)
    placement, forwarded = selector.parse_known_args(forwarded)
    threads = placement.cpu_threads
    argv = [
        *command(TRAINERS[args.mode], args.ranks),
        "--device-type=cpu",
        "--cpu-profile=auto",
        f"--cpu-threads={threads}",
        *forwarded,
    ]
    if any(arg.partition("=")[0] == "--device-type" for arg in forwarded):
        raise ValueError("The CPU entry sets --device-type=cpu")
    if args.ranks > 1:
        argv.append("--cpu-data-parallel")
    if args.numa_node is not None:
        argv[:0] = ["numactl", f"--cpunodebind={args.numa_node}", f"--membind={args.numa_node}"]
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        OMP_DYNAMIC="FALSE",
        MKL_DYNAMIC="FALSE",
    )
    os.execvp(argv[0], argv)


def regressions(args, forwarded):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        TORCH_COMPILE_DISABLE="1",
        NANOCHAT_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
        NANOCHAT_DSA_REPRO_DEVICE="cpu",
    )
    paths = [ROOT, ROOT / "tests", ROOT / "data"]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    if args.suite == "frontier":
        targets = sorted(glob.glob("tests/test_frontier_*_regressions.py", root_dir=ROOT))
        targets += ["tests/reproduce_frontier_precision.py", "tests/reproduce_frontier_dsa.py"]
    elif args.suite == "smoke":
        targets = ["tests/test_frontier_capacity.py", "tests/test_strict_evidence.py", "tests/test_diverse_facts.py"]
    else:
        targets = forwarded or ["tests", "data/tests", "data/data_auditor/tests"]
        forwarded = []

    argv = [*command("pytest"), "-p", "no:cacheprovider", "--tb=short", "-q", "-ra", *targets, *forwarded]
    if args.report_dir is None:
        return subprocess.call(argv, cwd=ROOT, env=env)

    from nanochat.run_identity import source_fingerprint

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = Path(mkdtemp(prefix=f"{args.suite}-", dir=args.report_dir.resolve()))
    log = report / "output.log"
    started = datetime.now(timezone.utc)
    with log.open("w", encoding="utf-8") as output:
        code = subprocess.call(argv, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
    result = {
        "schema_version": 1,
        "mode": args.suite,
        "device": "cpu",
        "exit_code": code,
        "status": "passed" if code == 0 else "regression_failed",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join(argv),
        "log": str(log),
        "source_sha256": source_fingerprint(ROOT)["sha256"],
    }
    pending = report / "result.json.tmp"
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(report / "result.json")
    print(report / "result.json")
    return code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    forwarded = []
    if "--" in argv:
        separator = argv.index("--")
        argv, forwarded = argv[:separator], argv[separator + 1 :]
    elif len(argv) > 2 and argv[0] == "gpu" and argv[2] in {"curriculum", "bench", "dense"}:
        argv, forwarded = argv[:3], argv[3:]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    entries = parser.add_subparsers(dest="entry", required=True)
    cuda = entries.add_parser(
        "gpu", allow_abbrev=False, help="CUDA training with automatic batch and precision defaults"
    )
    cuda.add_argument("family", choices=("auto", "a100", "a800", "h100", "consumer"))
    cuda.add_argument("mode", choices=(*TRAINERS, "curriculum", "bench", "dense", "check"))
    cuda.add_argument("--gpus", type=positive, default=1, help="number of visible local devices to use")
    cuda.add_argument("--accumulation-steps", type=positive, help="optimizer accumulation at the selected microbatch")
    cuda.add_argument("--dry-run", action="store_true", help="probe hardware and print the native trainer command")
    host = entries.add_parser("cpu", allow_abbrev=False, help="CPU training with explicit process placement")
    host.add_argument("mode", choices=("base", "sft"))
    host.add_argument("--ranks", type=positive, default=1)
    host.add_argument("--threads", type=positive, default=1)
    host.add_argument("--numa-node", type=int)
    checks = entries.add_parser("regression", allow_abbrev=False, help="run offline CPU regression tests")
    checks.add_argument("suite", choices=("cpu", "frontier", "smoke"))
    checks.add_argument("--report-dir", type=Path, help="save test log and JSON result")
    args = parser.parse_args(argv)
    try:
        return {"gpu": gpu, "cpu": cpu, "regression": regressions}[args.entry](args, forwarded)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
