"""Re-evaluate the post-training probes with exactly the SFT test policy."""

import argparse
import json
import math
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint
from .reasoning import cases
from .reason_run import _json, _write, _weight_digest
from .reason_eval import engine_draw, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    cfg = p.parse_args()
    root = cfg.root
    out = root / "post_results"
    out.mkdir(exist_ok=False)
    cpu = torch.device("cpu")
    baseline = root / "r1_mixed"
    source = json.loads((baseline / "summary.json").read_text())
    base, _, meta = build_model(baseline / "chatsft_checkpoints/reason", source["training"]["step"],
                                cpu, "eval", attention_backend="sdpa")
    if _weight_digest(base) != source["sha256"]["final_parameters"]:
        raise ValueError("Incorrect baseline")
    report = {}
    for name in ("process", "outcome", "dpo", "reject", "kd", "center", "grpo"):
        events = [json.loads(s) for s in (root / f"post{name}.log").read_text().splitlines()
                  if s.startswith("{")]
        if not events:
            raise ValueError("Missing stage evidence")
        entry = report[name] = dict(events=events, source=meta["checkpoint_id"])
        if name in {"process", "outcome"}:
            state = torch.load(root / f"{name}.pt", weights_only=True, map_location="cpu")
            if state["source"] != meta["checkpoint_id"] or state["kind"] != name:
                raise ValueError("Wrong reward head")
            entry.update(input_hashes=state["inputs"], head_l2=float(state["weight"].norm()))
            continue
        model, tok, info = build_model(root / name, 3, cpu, "eval", attention_backend="sdpa")
        opt = load_optimizer_checkpoint(root / name, 3, cpu)
        buffers = [v for st in opt["state"].values() for v in st.values() if torch.is_tensor(v)]
        distance = sum((a.detach().double() - b.detach().double()).square().sum().item()
                       for a, b in zip(model.parameters(), base.parameters(), strict=True)) ** 0.5
        if (not math.isfinite(distance) or not distance or not buffers or
                not all(torch.isfinite(v).all() for v in buffers)):
            raise ValueError("Invalid stage update")
        records, metrics = evaluate(cases("test"), engine_draw(model, tok), budget=64, seed=42)
        digest = _write(out / f"{name}.jsonl", "".join(_json(r) + "\n" for r in records))
        entry.update(parameter_delta_l2=distance, optimizer_tensors=len(buffers), metrics=metrics,
                     predictions_sha256=digest, checkpoint_id=info["checkpoint_id"])
    _write(out / "results.json", _json(report) + "\n")


if __name__ == "__main__":
    main()
