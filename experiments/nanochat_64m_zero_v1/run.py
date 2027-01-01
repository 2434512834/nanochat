"""Run the independent Mini corpus experiment on one Linux CUDA device."""

import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time


work = Path(sys.argv[1]).resolve()
repo = work / "source"
tag = "nanochat-64m-zero-v1"
env = dict(os.environ, NANOCHAT_OFFLINE="1", WANDB_MODE="disabled", PYTHONUNBUFFERED="1",
           HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="8", NANOCHAT_TRIAL_VOCAB="6400")
env.pop("NANOCHAT_STRICT_REPLAY", None)


def run(module, args, log, base_dir, seconds, *, epoch_cap=False):
    child_env = dict(env, NANOCHAT_BASE_DIR=str(base_dir))
    if epoch_cap:
        child_env["NANOCHAT_TRAINING_OPS"] = str(repo / "configs/training/minimind_zero_64m.json")
    else:
        child_env.pop("NANOCHAT_TRAINING_OPS", None)
    print(time.strftime("%Y-%m-%d %T"), log, flush=True)
    with (work / log).open("x", encoding="utf8") as output:
        proc = subprocess.Popen([sys.executable, "-m", module, *map(str, args)], cwd=repo, env=child_env,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(seconds)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(18)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
    if code:
        raise RuntimeError(f"{log} failed with status {code}")


def step_time(log, pattern):
    values = [float(value) / 1000 for value in re.findall(pattern, (work / log).read_text())]
    if len(values) < 5 or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError(f"The pilot did not yield five valid updates in {log}")
    return statistics.median(values[-5:])


def training_args():
    compute = ["--device-type=cuda", "--compute-dtype=bfloat16", "--attention-backend=sdpa",
               "--max-seq-len=768", "--execution-mode=eager", "--max-grad-norm=1", "--timing-warmup-steps=2"]
    base = [*compute, "--depth=8", "--aspect-ratio=96", "--head-dim=96", "--attention=gqa-4", "--window-pattern=L",
            "--text-profile=native", "--no-tie-word-embeddings", "--ffn-activation=swiglu", "--ffn-hidden-dim=2176",
            "--model-seed=42", "--matrix-optimizer=muon", "--device-batch-size=16", "--total-batch-size=49152",
            "--eval-tokens=98304", "--sample-every=-1", "--core-metric-every=-1", "--prefetch"]
    sft = [*compute, "--device-batch-size=8", "--total-batch-size=12288", "--chatcore-every=-1",
           "--embedding-lr=0.00001", "--unembedding-lr=0.0001", "--matrix-lr=0.001", "--load-optimizer=0"]
    return base, sft


def gpu_idle():
    cuda = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if cuda.strip():
        raise ValueError(f"The GPU has other compute processes: {cuda.strip()}")


def run_pilot(base, sft):
    comparison = json.loads((work / "tokenizer-comparison.json").read_bytes())
    heldout = comparison["results"]["heldout_base"]
    if comparison["vocab_size"] != 6400 or heldout["rows"] < 10000 or heldout["nanochat_roundtrip_errors"]:
        raise ValueError("Real tokenizer comparison failed before the pilot")
    fixture = work / "gpu-fixture"
    if not (fixture / "fixture-manifest.json").exists():
        run("scripts.prepare_minimind_smoke", [fixture], "gpu-fixture.log", work / "pilot", 300)
    gpu_idle()
    started = time.monotonic()
    pilot = work / "pilot"
    run("scripts.base_train", [*base, f"--dataset-path={fixture / 'base'}", f"--tokenizer-dir={fixture / 'tokenizer'}",
                              "--model-tag=pilot-base", "--num-iterations=12", "--warmup-steps=2", "--eval-final-only"],
        "pilot-base.log", pilot, 165)
    run("scripts.chat_sft", [*sft, f"--sft-dataset-path={fixture / 'sft'}", "--init-model-tag=pilot-base",
                            "--model-tag=pilot-sft", "--num-iterations=12", "--eval-tokens=24576",
                            "--warmup-steps=2", "--min-val-examples=1", "--min-val-targets=1", "--min-val-task-examples=1"],
        "pilot-sft.log", pilot, min(145, max(1, 305 - int(time.monotonic() - started))))
    base_time = step_time("pilot-base.log", r"host dt: ([\d.]+)ms")
    sft_time = step_time("pilot-sft.log", r"\| dt: ([\d.]+)ms")
    (work / "pilot-result.json").write_text(json.dumps(dict(base_step_seconds=base_time, sft_step_seconds=sft_time,
                                                          gpu_seconds=time.monotonic() - started)) + "\n")


def run_real_base_pilot(base):
    from scripts.minimind_workflow import verified_prepared

    verified_prepared(work / "base", "pretrain_t2t_mini.jsonl", None, binding=work / "base-data.sha256")
    gpu_idle()
    start = time.monotonic()
    run("scripts.base_train", [*base, f"--dataset-path={work / 'base'}", f"--tokenizer-dir={work / 'tokenizer'}",
                              "--model-tag=pilot-real-base", "--num-iterations=16", "--warmup-steps=3",
                              "--eval-final-only"], "pilot-real-base.log", work / "pilot", 135)
    seconds = step_time("pilot-real-base.log", r"host dt: ([\d.]+)ms")
    (work / "pilot-real-base-result.json").write_text(json.dumps(dict(step_seconds=seconds,
                                                                     gpu_seconds=time.monotonic() - start)) + "\n")


def main():
    from data.parquet.quality import sha256_file
    from nanochat.tokenizer import RustBPETokenizer
    from scripts.minimind_workflow import final_checkpoint

    if (work / "tests.exit").read_text().strip() != "0":
        raise ValueError("Cloud CPU tests are incomplete or failed")
    base, sft = training_args()
    if sys.argv[2:] == ["--pilot"]:
        run_pilot(base, sft)
        return
    if sys.argv[2:] == ["--real-base-pilot"]:
        run_real_base_pilot(base)
        return
    admission = json.loads((work / "admission.json").read_bytes())
    if admission["status"] != "pass" or any(sha256_file(work / name) != digest
                                            for name, digest in admission["bound_files"].items()):
        raise ValueError("The prepared experiment differs from its admission record")
    RustBPETokenizer.from_directory(work / "tokenizer", expected_sha256=admission["tokenizer_sha256"])
    pilot_path = work / "pilot-result.json"
    if not pilot_path.exists():
        run_pilot(base, sft)
    pilot_record = json.loads(pilot_path.read_bytes())
    real_pilot_path = work / "pilot-real-base-result.json"
    if (work / "pilot-real-base.log").exists() and not real_pilot_path.exists():
        raise ValueError("Real-data GPU pilot did not pass")
    if real_pilot_path.exists():
        real_pilot = json.loads(real_pilot_path.read_bytes())
        pilot_record["gpu_seconds"] += real_pilot["gpu_seconds"]
        pilot_record["base_step_seconds"] = max(pilot_record["base_step_seconds"], real_pilot["step_seconds"])
    gpu_idle()
    started = time.monotonic() - pilot_record["gpu_seconds"]

    def remaining():
        return int(7200 - (time.monotonic() - started)) - 25

    base_time = pilot_record["base_step_seconds"]
    sft_time = pilot_record["sft_step_seconds"]
    base_updates = int(3250 / (1.12 * base_time))
    sft_time_budget = int(2350 / (1.12 * sft_time))
    coverage = json.loads((work / "sft" / "coverage.json").read_bytes())["coverage"]["train"]
    sft_positions = sum(row["inputs"] - row["rows"] for row in coverage.values())
    sft_updates = min(sft_time_budget, sft_positions // 12288)
    if min(base_updates, sft_updates) <= 0 or remaining() < 6200:
        raise ValueError("Pilot left insufficient authorized time or dataset coverage")
    (work / "training-plan.json").write_text(json.dumps(dict(
        base_max_updates=base_updates, sft_max_updates=sft_updates, base_step_seconds=base_time,
        sft_step_seconds=sft_time, pilot_gpu_seconds=time.monotonic() - started, total_gpu_seconds=7200,
    ), indent=2) + "\n")

    def budget(step):
        return ["--gpu-budget-hours=2", f"--budget-spent-gpu-hours={(time.monotonic() - started) / 3600:.9f}",
                f"--budget-expected-step-seconds={1.12 * step:.4f}", "--budget-reserve-seconds=480",
                "--save-every-seconds=600"]

    ckpts = work / "checkpoints"
    run("scripts.base_train", [*base, *budget(base_time), f"--dataset-path={work / 'base'}",
                              f"--tokenizer-dir={work / 'tokenizer'}", f"--model-tag={tag}",
                              f"--num-iterations={base_updates}", "--finalize-at-epoch-cap", "--eval-every=1000"],
        "base.log", ckpts, min(3900, remaining() - 2700), epoch_cap=True)
    base_ref = final_checkpoint(ckpts, "base", tag, work / "tokenizer", data_dir=work / "base")
    if not base_ref:
        raise ValueError("Base finished without an eligible final checkpoint")
    base_id = base_ref.checkpoint_id
    run("experiments.nanochat_64m_zero_v1.evaluate", [work, "base", base_ref.directory, base_ref.step],
        "base-eval.log", ckpts, min(110, remaining() - 2500))
    remaining_steps = int(max(0, remaining() - 510) / (1.12 * sft_time))
    planned_sft = min(sft_updates, remaining_steps)
    if planned_sft < 1:
        raise ValueError("Safe remaining budget cannot support an SFT update")
    epoch_estimate = math.ceil(sft_positions / (0.75 * 12288))
    if min(sft_time_budget, remaining_steps) >= epoch_estimate:
        planned_sft = -1
    run("scripts.chat_sft", [*sft, *budget(sft_time), f"--sft-dataset-path={work / 'sft'}",
                            f"--init-model-tag={tag}", f"--init-checkpoint-id={base_id}", f"--model-tag={tag}-sft",
                            f"--num-iterations={planned_sft}", "--eval-tokens=1572864", "--eval-every=2000",
                            "--min-val-task-examples=1"], "sft.log", ckpts, remaining() - 400)
    sft_ref = final_checkpoint(ckpts, "sft", f"{tag}-sft", work / "tokenizer", data_dir=work / "sft", parent_id=base_id)
    if not sft_ref:
        raise ValueError("SFT finished without an eligible final checkpoint")
    run("experiments.nanochat_64m_zero_v1.evaluate", [work, "sft", sft_ref.directory, sft_ref.step],
        "sft-eval.log", ckpts, remaining())
    def reference(checkpoint):
        return dict(step=checkpoint.step, checkpoint_id=checkpoint.checkpoint_id, path=str(checkpoint.directory))

    (work / "gpu-finished.json").write_text(json.dumps(dict(gpu_seconds=time.monotonic() - started,
                                                           base=reference(base_ref), sft=reference(sft_ref))) + "\n")
    baseline = work / "full_sft_zero_768.pth"
    official = Path(os.getenv("NANOCHAT_MINIMIND_OFFICIAL", work / "official"))
    if baseline.is_file() and remaining() >= 90:
        run("scripts.minimind_eval", [sft_ref.directory, "--step", sft_ref.step, "--baseline", "zero",
                                     "--baseline-dir", official, "--baseline-weights", baseline,
                                     "--dialogue", "eval/fixtures/minimind_dialogue.jsonl", "--output-tokens", 96,
                                     "--output", work / "zero-dialogue.json"], "zero-dialogue.log", ckpts, remaining())
    (work / "gpu-total-seconds.txt").write_text(f"{time.monotonic() - started:.3f}\n")


if __name__ == "__main__":
    with (work / ".gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
