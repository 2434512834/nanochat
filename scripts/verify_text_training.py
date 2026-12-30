"""Offline integration and process-restart checks for the pure-text training path."""

import argparse
import json
import os
from pathlib import Path
import random
import runpy
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.validation.training import _exact, _norm, _require


ROOT = Path(__file__).resolve().parents[1]
STEPS = 8
MIDPOINT = STEPS // 2
TAG = "text-verification"
OVERFIT_PROMPT = "固定口令是什么？"
OVERFIT_REPLY = "蓝色月亮"
MODULES = {"base": "scripts.base_train", "sft": "scripts.chat_sft"}


def _checkpoint(root, stage, tag=TAG):
    return root / ("base_checkpoints" if stage == "base" else "chatsft_checkpoints") / tag


def _observe(stage, stop, fault, arguments):
    """Instrument the real training process at loader, model and update boundaries."""
    import numpy as np
    import torch

    from nanochat import checkpoint_manager
    from nanochat.exposure_audit import ExposureAudit
    from nanochat.gpt import GPT
    from nanochat.optim import MuonAdamW
    from nanochat.run_identity import RunRecorder

    root = Path(os.environ["NANOCHAT_BASE_DIR"])
    cuda = "--device-type=cuda" in arguments
    random.seed(171)
    np.random.seed(191)
    torch.use_deterministic_algorithms(True)
    forward, update, log = GPT.forward, MuonAdamW.step, RunRecorder.log
    batches, sample_ids, updates = [], [], []
    model = None

    if stage == "base":
        record_step = ExposureAudit.record_step

        def capture_samples(self, step, packed_refs, **fields):
            sample_ids.extend(packed_refs)
            return record_step(self, step, packed_refs, **fields)

        ExposureAudit.record_step = capture_samples
    else:
        from scripts import chat_sft_core

        training_batches = chat_sft_core.training_batches

        def capture_samples(*args, **kwargs):
            for batch in training_batches(*args, **kwargs):
                sample_ids.append(batch[2])
                yield batch

        chat_sft_core.training_batches = capture_samples

    def capture_forward(self, inputs, targets=None, *args, **kwargs):
        nonlocal model
        if self.training and torch.is_grad_enabled() and targets is not None:
            model = self
            documents = kwargs["document_ids"]
            batches.append(tuple(t.detach().cpu().clone() for t in (inputs, targets, documents)))
        return forward(self, inputs, targets, *args, **kwargs)

    def capture_update(self, *args, **kwargs):
        boundary = root / f"{stage}-initial.pt"
        if not boundary.exists():
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, boundary)
            if stage == "sft":
                torch.save(self.state_dict()["state"], root / "sft-initial-moments.pt")
        params = [parameter for group in self.param_groups for parameter in group["params"]]
        before = [parameter.detach().cpu().clone() for parameter in params]
        grads = [None if parameter.grad is None else parameter.grad.detach().cpu().clone()
                 for parameter in params]
        result = update(self, *args, **kwargs)
        deltas = [parameter.detach().cpu().double() - old.double()
                  for parameter, old in zip(params, before, strict=True)]
        updates.append({"grads": grads, "deltas": deltas})
        return result

    def capture_event(self, event, *, step=None, **fields):
        result = log(self, event, step=step, **fields)
        if event == "update":
            _require(len(updates) == 1 and batches and sample_ids, "Unobserved training inputs or update")
            metrics = {key: fields[key] for key in ("loss_nats_sum", "valid_targets", "learning_rates")}
            random_draws = [random.random(), float(np.random.random()), torch.rand(()).item()]
            if cuda:
                random_draws.append(torch.rand((), device="cuda").item())
            with (root / f"{stage}-update-{step}.pt").open("xb") as stream:
                torch.save(dict(updates.pop(), **metrics, batches=batches, sample_ids=sample_ids,
                                random_draws=random_draws), stream)
            batches.clear()
            sample_ids.clear()
            if stop == "signal" and step == MIDPOINT:
                os.kill(os.getpid(), signal.SIGTERM)
        return result

    GPT.forward, MuonAdamW.step, RunRecorder.log = capture_forward, capture_update, capture_event

    if stop == "crash":
        publish = checkpoint_manager.publish_checkpoint_labels

        def crash_after_checkpoint(directory, step, *args, **kwargs):
            result = publish(directory, step, *args, **kwargs)
            if step == MIDPOINT:
                os._exit(75)
            return result

        checkpoint_manager.publish_checkpoint_labels = crash_after_checkpoint

    if fault == "validation":
        from eval import loss_eval

        def fail_validation(*args, **kwargs):
            raise RuntimeError("injected final validation failure")

        if stage == "base":
            loss_eval.evaluate_bpb = fail_validation
        else:
            loss_eval.evaluate_sft_metrics = fail_validation

    sys.argv = [MODULES[stage], *arguments]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        runpy.run_module(MODULES[stage], run_name="__main__")


def _write_data(path, *, chat=False, overfit=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for split, count in (("train", 32), ("val", 9), ("test", 7)):
        folder = path / split
        folder.mkdir(parents=True)
        rows = []
        for index in range(count):
            text = f"{split} 第 {index} 号，温度 {index + 17}°。 " + "晴天 Sunny。 " * (index % 6 + 1)
            if overfit and not chat:
                text = f"{split} {index}。" + "蓝色月亮。 " * 8
            row = {"text": text, "sample_id": f"{split}:{index}", "source_id": "verification"}
            if chat:
                row["text"] = f"独立会话 {split} {index}"
                row["sample_id"] = f"chat:{split}:{index}"
                if overfit and split == "train" and index == 0:
                    row["turns"] = [OVERFIT_PROMPT, OVERFIT_REPLY]
                elif overfit:
                    row["turns"] = [f"{OVERFIT_PROMPT} {split} {index}", OVERFIT_REPLY]
                else:
                    row["turns"] = [f"{split} {index} 的天气？", "晴天 Sunny.", f"{split} 数字 {index + 2}？",
                                    f"{split} 记录 {index} " + "好" * (index % 5 + 1)]
            rows.append(row)
        if chat and not overfit and split == "train":
            rows.append({"text": "缺少回复", "sample_id": "invalid", "source_id": "verification",
                         "turns": ["这里没有答案", ""]})
        pq.write_table(pa.Table.from_pylist(rows), folder / "tiny.parquet", row_group_size=4)


class Verification:
    def __init__(self, work, device, timeout, report):
        self.work = work
        self.device = device
        self.timeout = timeout
        self.report = report

    def launch(self, root, command, *, expected=0, message=None, prefetch=0):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("NANOCHAT_")
               and key not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")}
        env.update(NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1",
                   WANDB_MODE="disabled", TORCHDYNAMO_DISABLE="1", PYTHONHASHSEED="42",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NANOCHAT_DTYPE="float32", NANOCHAT_STRICT_REPLAY="1",
                   NANOCHAT_PREFETCH_BATCHES=str(prefetch))
        if self.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env, text=True,
                                encoding="utf-8", errors="replace", capture_output=True,
                                timeout=self.timeout)
        module = command[1] if command[0] == "-m" else MODULES[command[2]]
        log = result.stdout + result.stderr
        self.report["processes"].append({"module": module, "exit_code": result.returncode,
                                         "expected_exit_code": expected})
        print(f"{module}: exit {result.returncode} (expected {expected if expected is not None else 'nonzero'})",
              file=sys.stderr, flush=True)
        _require(result.returncode == expected if expected is not None else result.returncode != 0,
                 f"{module} exited {result.returncode}, expected {expected}\n{log[-4500:]}")
        _require(message is None or message in log, f"{module} did not report {message!r}\n{log[-4500:]}")
        return result.stdout

    def train(self, root, stage, arguments, *, stop=None, fault=None, expected=0, prefetch=0, observe=True):
        if observe:
            command = ["-c", "from scripts.verify_text_training import _observe; "
                       "import sys; _observe(*sys.argv[1:4], sys.argv[4:])",
                       stage, stop or "", fault or "", *arguments]
        else:
            command = ["-m", MODULES[stage], *arguments]
        self.launch(root, command, expected=expected,
                    message="injected final validation failure" if fault else None, prefetch=prefetch)

    def tokenizer(self, root, data, *, replay=False):
        from scripts.tok_train import canonical_sha256, file_record

        command = ["-m", "scripts.tok_train", f"--dataset-path={data}", "--character", "--vocab-size=320"]
        self.launch(root, command)
        if replay:
            self.launch(root, [*command, "--verify-sampled-stream"])
        manifest = json.loads((root / "tokenizer" / "training_manifest.json").read_bytes())
        shard = "train/tiny.parquet"
        expected = canonical_sha256([("root", shard, file_record(data / shard)["sha256"])])
        _require(manifest["sampling_policy"]["ordered_shards_sha256"] == expected,
                 "Tokenizer provenance includes a shard outside Train")
        return {"vocab_size": manifest["actual_vocab_size"],
                "sha256": manifest["tokenizer_snapshot_sha256"], "training_shard": shard,
                "sampled_documents": manifest["sampled"]["documents"]}

    def base_args(self, root, data, *, steps=STEPS, prefetch=False):
        return [
            f"--device-type={self.device}", "--compute-dtype=float32", "--fp32-matmul-mode=strict",
            "--attention-backend=sdpa", "--cuda-graph=off",
            "--depth=1", "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
            "--window-pattern=L", "--max-seq-len=128", "--ffn-align=64", "--embedding-precision=C",
            "--device-batch-size=1", "--total-batch-size=256", f"--num-iterations={steps}",
            "--packing-buffer-size=4", "--eval-every=1", "--eval-final-only", "--eval-tokens=512",
            "--core-metric-every=-1", "--sample-every=-1", f"--save-every={MIDPOINT}",
            f"--model-tag={TAG}", f"--dataset-path={data}", "--track-packed-refs",
            f"--exposure-audit-dir={root / 'exposure'}", "--warmup-steps=2", "--warmdown-ratio=.5",
            "--final-lr-frac=.1",
            "--model-seed=123", "--data-shuffle-seed=321", "--weight-decay=0",
            "--prefetch" if prefetch else "--no-prefetch",
        ]

    def sft_args(self, data, *, steps=STEPS, tag=TAG):
        return [
            f"--device-type={self.device}", "--compute-dtype=float32", "--fp32-matmul-mode=strict",
            "--attention-backend=sdpa", "--cuda-graph=off",
            "--max-seq-len=128", "--device-batch-size=1", "--total-batch-size=256",
            f"--num-iterations={steps}", "--eval-every=-1", "--eval-tokens=1152",
            "--chatcore-every=-1", "--sft-test-tokens=896", f"--save-every={MIDPOINT}",
            f"--model-tag={tag}", f"--sft-dataset-path={data}",
            "--min-val-examples=1", "--min-val-targets=1", "--min-val-task-examples=1",
            "--final-lr-frac=.1",
        ]

    def state(self, root, stage, step=STEPS):
        import torch
        from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer

        return load_checkpoint_with_tokenizer(_checkpoint(root, stage), step,
                                              torch.device("cpu"), load_optimizer=True)

    def final(self, root, stage, step=STEPS, tag=TAG):
        output = self.launch(root, ["-m", "scripts.training_result", "checkpoint", str(root), tag, stage])
        _require(output == f"{step}\n",
                 f"{stage} final checkpoint query did not return exactly step {step}: {output!r}")

    def recover_quality(self, root, stage, arguments, pending):
        update_files = set(root.glob(f"{stage}-update-*.pt"))
        _require(len(update_files) == STEPS, f"{stage} did not reach the final update boundary")
        self.train(root, stage, arguments)
        self.final(root, stage)
        recovered = self.state(root, stage)
        _require(update_files == set(root.glob(f"{stage}-update-*.pt")),
                 f"{stage} applied an update during evaluation-only recovery")
        for key, before, after in zip(("weights", "optimizer"), pending[:2], recovered[:2], strict=True):
            _exact(before, after, f"{stage}.evaluation-only.{key}")
        _require(pending[2]["checkpoint_id"] == recovered[2]["checkpoint_id"],
                 f"Evaluation-only recovery replaced the {stage} checkpoint")
        return recovered

    def compare(self, stage, roots, left, right):
        import torch

        if stage == "sft":
            tokenizer = left[3]
            assistant_start = tokenizer.encode_special("<|assistant_start|>")
            assistant_end = tokenizer.encode_special("<|assistant_end|>")
        rows = []
        for step in range(1, STEPS + 1):
            runs = [torch.load(root / f"{stage}-update-{step}.pt", map_location="cpu", weights_only=True)
                    for root in roots]
            event, replayed = runs
            _exact(event, replayed, f"{stage}.{step}")
            valid = sum(targets.ne(-1).sum().item() for _, targets, _ in event["batches"])
            _require(valid == event["valid_targets"] and valid > 0, "Incorrect effective target count")
            for inputs, targets, documents in event["batches"]:
                shifted = targets[:, :-1].ne(-1)
                _require(torch.equal(targets[:, :-1][shifted], inputs[:, 1:][shifted]),
                         f"{stage}.{step}: training target is misaligned")
                boundary = documents[:, :-1].ne(documents[:, 1:])
                _require(not (shifted & boundary).any().item(),
                         f"{stage}.{step}: supervised transition crosses a packed boundary")
                if stage == "sft":
                    for input_row, target_row in zip(inputs.tolist(), targets.tolist(), strict=True):
                        supervising = False
                        for token, target in zip(input_row, target_row, strict=True):
                            if token == assistant_start:
                                supervising = True
                            elif token == assistant_end:
                                supervising = False
                            _require(supervising == (target != -1),
                                     f"sft.{step}: supervision did not match assistant content and end")
            rows.append(dict(step=step, valid_targets=valid, loss=event["loss_nats_sum"] / valid,
                             learning_rates=event["learning_rates"],
                             gradient_norm=_norm(event["grads"], "gradient"),
                             update_norm=_norm(event["deltas"], "parameter update")))
        for field, a, b in zip(("weights", "optimizer"), left[:2], right[:2], strict=True):
            _exact(a, b, f"{stage}.{field}")
        if stage == "base":
            _exact(left[2]["dataloader"], right[2]["dataloader"], "base.dataloader")
            for field in ("torch_rng_states", "smooth_train_loss", "cumulative_data_metrics",
                          "source_supervised_tokens", "domain_supervised_tokens"):
                _exact(left[2]["loop_state"][field], right[2]["loop_state"][field], f"base.{field}")
        else:
            for field in ("rank_states", "committed_examples", "committed_targets", "processed_input_tokens",
                          "smooth_train_loss"):
                _exact(left[2]["sft_resume"][field], right[2]["sft_resume"][field], f"sft.{field}")
        return rows

    def chat(self, root, prompt, *, tag=TAG):
        output = self.launch(root, ["-m", "scripts.chat_cli", f"--device-type={self.device}",
                                    "--attention-backend=sdpa", "--sdpa-kernel=math", "--temperature=0",
                                    "--max-new-tokens=12", "--enable-tools=0", "--json",
                                    f"--model-tag={tag}", f"--prompt={prompt}"])
        response = json.loads(output.splitlines()[-1])
        _require(response["raw_token_ids"], "Chat CLI produced no model tokens")
        return response

    def smoke(self):
        import torch
        from nanochat.prefetch import SUPPORTED as base_prefetch_supported

        base_data, chat_data = self.work / "base-data", self.work / "chat-data"
        _write_data(base_data)
        _write_data(chat_data, chat=True)
        continuous, interrupted = self.work / "continuous", self.work / "interrupted"
        roots = (continuous, interrupted)
        self.report["tokenizer"] = self.tokenizer(continuous, base_data, replay=True)
        shutil.copytree(continuous / "tokenizer", interrupted / "tokenizer")
        self.train(continuous, "base", self.base_args(continuous, base_data))
        self.final(continuous, "base")
        base_args = self.base_args(interrupted, base_data, prefetch=base_prefetch_supported)
        self.train(interrupted, "base", base_args, stop="signal")
        self.state(interrupted, "base", MIDPOINT)
        self.train(interrupted, "base", [*base_args, f"--resume-from-step={MIDPOINT}"],
                   fault="validation", expected=None)
        pending_base = self.state(interrupted, "base")
        _require(pending_base[2]["optimization_run"]["status"] == "evaluation_failed",
                 "Base did not record the final validation failure")
        recovered_base = self.recover_quality(
            interrupted, "base", [*base_args, f"--resume-from-step={STEPS}"], pending_base,
        )
        parent = self.state(continuous, "base")
        self.report["base"] = {"steps": self.compare("base", roots, parent, recovered_base),
                               "comparison": "bitwise", "stop": "SIGTERM",
                               "prefetch": [False, base_prefetch_supported],
                               "prefetch_unavailable_reason": (None if base_prefetch_supported
                                                               else "Python lacks Linux memfd/eventfd APIs"),
                               "final_eval_failure_recovered": True, "validation_bpb": parent[2]["val_bpb"]}

        sft_args = self.sft_args(chat_data)
        self.train(continuous, "sft", sft_args)
        self.train(interrupted, "sft", sft_args, stop="crash", expected=75, prefetch=2)
        self.state(interrupted, "sft", MIDPOINT)
        self.train(interrupted, "sft", [*sft_args, f"--resume-step={MIDPOINT}"],
                   fault="validation", expected=None, prefetch=2)
        pending_sft = self.state(interrupted, "sft")
        report_path = _checkpoint(interrupted, "sft") / f"sft_eval_{STEPS:06d}.json"
        failure_report = json.loads(report_path.read_bytes())
        _require(failure_report["status"] == "evaluation_failed"
                 and failure_report["checkpoint_id"] == pending_sft[2]["checkpoint_id"],
                 "SFT did not bind the final validation failure to retained weights")
        recovered_sft = self.recover_quality(
            interrupted, "sft", [*sft_args, f"--resume-step={STEPS}"], pending_sft,
        )
        for root in roots:
            self.final(root, "sft")
            initial = torch.load(root / "sft-initial.pt", map_location="cpu", weights_only=True)
            _exact(initial, dict(parent[0]), "sft.parent.initial_weights")
            moments = torch.load(root / "sft-initial-moments.pt", map_location="cpu", weights_only=True)
            _exact(moments, parent[1]["state"], "sft.parent.initial_optimizer_moments")
        sft = self.state(continuous, "sft")
        _require(sft[2]["sft_parent_id"] == parent[2]["checkpoint_id"], "SFT bound the wrong parent")
        metrics = json.loads((_checkpoint(continuous, "sft") / f"sft_eval_{STEPS:06d}.json").read_bytes())
        _require(metrics["validation"]["assistant_end_count"] > 0 and metrics["test"]["valid_targets"] > 0,
                 "Missing end-of-answer or held-out evaluation")
        response = self.chat(continuous, "你好，temperature 17？")
        self.report["sft"] = {"steps": self.compare("sft", roots, sft, recovered_sft),
                              "comparison": "bitwise", "stop": "process_exit", "prefetch_depths": [0, 2],
                              "parent_weights_bitwise": True, "parent_optimizer_moments_bitwise": True,
                              "final_eval_failure_recovered": True,
                              "validation": metrics["validation"],
                              "test": metrics["test"], "generation": response}

        epoch_tag = "full-epoch"
        epoch_args = self.sft_args(chat_data, steps=-1, tag=epoch_tag)
        self.train(continuous, "sft", [*epoch_args, f"--init-model-tag={TAG}"], observe=False)
        path = _checkpoint(continuous, "sft", epoch_tag)
        epoch = json.loads(max(path.glob("meta_*.json")).read_bytes())
        coverage = epoch["sft_coverage"]
        self.report["sft"]["full_epoch"] = coverage
        _require(epoch["sft_resume"]["epoch_exhausted"] and coverage["committed_examples"] == 32
                 and coverage["rejected_examples"] == 1,
                 f"SFT full epoch checkpoint has incomplete coverage: {coverage!r}")
        self.final(continuous, "sft", epoch["step"], tag=epoch_tag)

    def overfit(self):
        root = self.work / "memorization"
        base_data, chat_data = self.work / "memorization-base", self.work / "memorization-chat"
        _write_data(base_data, overfit=True)
        _write_data(chat_data, chat=True, overfit=True)
        tokenizer = self.tokenizer(root, base_data)
        self.train(root, "base", [*self.base_args(root, base_data, steps=64), "--save-every=0",
                                  "--unembedding-lr=.08"], observe=False)
        self.final(root, "base", 64)
        self.train(root, "sft", [*self.sft_args(chat_data, steps=96), "--save-every=0", "--load-optimizer=0",
                                 "--embedding-lr=.01", "--unembedding-lr=.02", "--matrix-lr=.02",
                                 "--final-lr-frac=.3"], observe=False)
        self.final(root, "sft", 96)
        result = {}
        for stage in ("base", "sft"):
            events = [json.loads(line) for path in _checkpoint(root, stage).rglob("events.jsonl")
                      for line in path.read_text(encoding="utf-8").splitlines()]
            updates = sorted((row for row in events if row["event"] == "update"), key=lambda row: row["step"])
            first, last = [row["loss_nats_sum"] / row["valid_targets"] for row in (updates[0], updates[-1])]
            _require(last < first * 0.5, f"{stage} memorization loss did not fall by half: {first} -> {last}")
            result[stage] = {"first_training_loss": first, "last_training_loss": last}
        response = self.chat(root, OVERFIT_PROMPT)
        from nanochat.tokenizer import RustBPETokenizer

        assistant_end = RustBPETokenizer.from_directory(root / "tokenizer").encode_special("<|assistant_end|>")
        _require(response["content"] == OVERFIT_REPLY and response["terminal_token_id"] == assistant_end,
                 f"SFT did not reproduce the trained response and assistant end: {response!r}")
        result["sft"]["generation"] = response
        self.report["overfit"] = dict(result, tokenizer=tokenizer)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-type", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("smoke", "overfit", "all"), default="smoke")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout in seconds per child process")
    args = parser.parse_args(argv)
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    report = {"device": args.device_type, "mode": args.mode, "processes": [],
              "precision": "strict_fp32", "attention": "sdpa"}
    try:
        import torch

        _require(args.device_type != "cuda" or torch.cuda.is_available(), "CUDA is unavailable")
        report["torch_version"] = str(torch.__version__)
        if args.device_type == "cuda":
            report.update(gpu=torch.cuda.get_device_name(), cuda_version=torch.version.cuda)
        torch.set_num_threads(1)
        with TemporaryDirectory(prefix="nanochat-text-verification-") as directory:
            verifier = Verification(Path(directory), args.device_type, args.timeout, report)
            if args.mode in ("smoke", "all"):
                verifier.smoke()
            if args.mode in ("overfit", "all"):
                verifier.overfit()
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=str(error), error_type=type(error).__name__)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
