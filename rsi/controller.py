"""Sequential, fixed-step candidate search. Run with python -m rsi.controller."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from rsi.curriculum import mine, partition, score, validation
from scripts.post_train import ValidationRejected, digest, read_rows, run


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def identity(path, step, meta):
    filename = f"model_{step:06d}.pt"
    record = next(r for r in meta["checkpoint_manifest"]["files"] if r["path"] == filename)
    return dict(path=str(path), step=step, checkpoint_id=meta["checkpoint_id"],
                weights_sha256=record["sha256"], tokenizer_sha256=meta["tokenizer"]["sha256"])


def improves(parent, child, initial_bpb, after_bpb, tolerance):
    return (sum(child) > sum(parent) and all(c >= p for c, p in zip(child, parent, strict=True))
            and after_bpb <= initial_bpb + tolerance)


class Controller:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.output).resolve()
        self.device = torch.device(args.device)
        self.started = time.monotonic()
        self.state = dict(config=vars(args), history=[], status="running")
        self.general = self.root / "general.jsonl"

    def check(self):
        if time.monotonic() - self.started >= self.args.seconds:
            raise TimeoutError("Experiment budget exhausted")

    def save(self):
        self.state["elapsed_seconds"] = time.monotonic() - self.started
        write_json(self.root / "archive.json", self.state)

    def load(self, path, step):
        self.check()
        # Match post_train's forward precision even when evaluating on CPU.
        cpu = self.device.type == "cpu"
        model, tok, meta = build_model(
            path, step, self.device, "train",
            precision_policy=resolve_precision_policy(self.device, "float32") if cpu else None,
            allow_precision_change=cpu)
        backend = self.state.setdefault("attention_backend", model.attention_backend)
        if backend != model.attention_backend:
            raise ValueError("Attention backend changed between candidates")
        model.eval()
        return model, tok, meta

    def trial(self, folder, parent, train, kind, lr, seed, record):
        args = self.args
        output = folder / "candidate"
        valid = self.root / f"{kind}-dev.jsonl"
        if hashlib.sha256(self.general.read_bytes()).hexdigest() != self.state["general_sha256"]:
            raise ValueError("General corpus changed")
        if read_rows(str(valid), {}) != validation(self.tasks["dev"], kind):
            raise ValueError("Development data changed")
        cmd = ["--source", parent["path"], "--source-step", str(parent["step"]),
               "--output", str(output), "--train", str(train), "--valid", str(valid),
               "--general", str(self.general), "--device", args.device, "--steps", str(args.steps),
               "--seed", str(seed), "--lr", str(lr), "--max-bpb-increase", str(args.max_bpb_increase)]
        if hashlib.sha256(train.read_bytes()).hexdigest() != record["train_sha256"]:
            raise ValueError("Training data changed")
        record.update(command=cmd, dev_sha256=hashlib.sha256(valid.read_bytes()).hexdigest())
        self.save()
        try:
            run(kind, cmd, check_budget=self.check)
        except ValidationRejected as exc:
            if not all(math.isfinite(v) for v in exc.after.values()):
                raise FloatingPointError("Nonfinite candidate evaluation") from exc
            record.update(status="rejected_validation", baseline=exc.baseline, after=exc.after)
            return
        model, tok, meta = self.load(output, args.steps)
        candidate = identity(output, args.steps, meta)
        prov = meta["provenance"]
        if (prov["source_checkpoint_id"] != parent["checkpoint_id"]
                or prov["config"]["attention_backend"] != self.state["attention_backend"]
                or candidate["tokenizer_sha256"] != parent["tokenizer_sha256"]
                or prov["data_sha256"][str(valid)] != record["dev_sha256"]
                or prov["data_sha256"][str(train)] != record["train_sha256"]
                or prov["data_sha256"][str(self.general)] != self.state["general_sha256"]):
            raise ValueError("Candidate lineage mismatch")
        candidate["correct"] = score(model, tok, self.tasks["selection"], self.check)
        self.check()
        record.update(candidate=candidate, baseline=meta["baseline"], after=meta["after"])
        initial = self.state.setdefault("initial_bpb", meta["baseline"]["general_bpb"])
        if improves(parent["correct"], candidate["correct"], initial,
                    meta["after"]["general_bpb"], args.max_bpb_increase):
            record["status"] = "eligible"
        else:
            record["status"] = "rejected_selection"

    def search(self):
        args = self.args
        self.tasks = partition(args.seed, args.count, args.rounds)
        self.general.write_bytes(Path(args.general).read_bytes())
        general = read_rows(str(self.general), {})
        prompts = {p.prompt for rows in self.tasks.values() for p in rows}
        if any(row.get("text", "").strip() in prompts for row in general):
            raise ValueError("General corpus overlaps arithmetic tasks")
        self.state["general_sha256"] = hashlib.sha256(self.general.read_bytes()).hexdigest()
        for kind in ("kd", "dpo"):
            write_rows(self.root / f"{kind}-dev.jsonl", validation(self.tasks["dev"], kind))
        self.state["splits"] = {str(k): digest([asdict(p) for p in v]) for k, v in self.tasks.items()}
        model, tok, meta = self.load(Path(args.source).resolve(), args.source_step)
        parent = identity(Path(args.source).resolve(), args.source_step, meta)
        parent["correct"] = score(model, tok, self.tasks["selection"], self.check)
        self.state.update(initial=parent, best=parent)
        self.save()
        for index in range(args.rounds):
            seed = args.seed + index * 100000
            if index:
                model, tok, meta = self.load(parent["path"], parent["step"])
                if identity(parent["path"], parent["step"], meta)["weights_sha256"] != parent["weights_sha256"]:
                    raise ValueError("Parent changed")
            diagnosis, kd, dpo = mine(model, tok, self.tasks[index], parent["checkpoint_id"], seed, self.check)
            del model, tok
            history = dict(parent=parent, diagnosis=diagnosis, trials=[])
            self.state["history"].append(history)
            folder = self.root / f"round-{index:03d}"
            folder.mkdir()
            for kind, rows in (("kd", kd), ("dpo", dpo)):
                if not rows:
                    continue
                train = folder / f"{kind}.jsonl"
                write_rows(train, rows)
                train_sha = hashlib.sha256(train.read_bytes()).hexdigest()
                for n, lr in enumerate(args.lr):
                    self.check()
                    gc.collect()
                    trial_dir = folder / f"{kind}-{n}"
                    trial_dir.mkdir()
                    entry = dict(kind=kind, lr=lr, status="running", train_sha256=train_sha)
                    history["trials"].append(entry)
                    self.trial(trial_dir, parent, train, kind, lr, seed, entry)
                    self.save()
            self.check()
            eligible = [t for t in history["trials"] if t["status"] == "eligible"]
            if eligible:
                winner = max(eligible, key=lambda t: (sum(t["candidate"]["correct"]), -t["after"]["general_bpb"]))
                winner["status"] = "accepted"
                parent = winner["candidate"]
                self.state["best"] = parent
            history["selected"] = parent["checkpoint_id"]
            self.save()

    def execute(self):
        self.root.mkdir(parents=True, exist_ok=False)
        try:
            self.search()
            self.state["status"] = "completed"
        except Exception as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "failed"
            self.state.update(status=status, error=str(exc))
            for history in self.state["history"]:
                for trial in history["trials"]:
                    if trial["status"] == "running":
                        trial.update(status=status, error=str(exc))
            raise
        finally:
            self.save()
        return self.state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "general", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--count", type=int, default=8, help="problems per level per split")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--lr", nargs="+", type=float, default=[1e-5, 3e-5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-bpb-increase", type=float, default=0.02)
    args = parser.parse_args(argv)
    if (min(args.rounds, args.count, args.steps, args.seconds) < 1 or args.source_step < 0
            or not 0 <= args.max_bpb_increase < math.inf or not all(0 < lr < math.inf for lr in args.lr)
            or len(set(args.lr)) != len(args.lr)):
        parser.error("Invalid experiment budget, source step or learning rates")
    state = Controller(args).execute()
    print(json.dumps(state["best"]))
    return state


if __name__ == "__main__":
    main()
