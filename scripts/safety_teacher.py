"""Produce only independently verifiable local sequence-KD targets."""

import argparse
from hashlib import sha256
from pathlib import Path
import torch

from nanochat.agent.inference import offline
from nanochat.checkpoint_manager import build_model
from scripts.kd_generate import InvalidAnswer, generate
from scripts.safety_data import bundle, digest, dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    offline()
    rows, _ = bundle(a.data)
    model, tok, meta = build_model(
        a.source_dir, a.source_step, torch.device("cpu"), "eval"
    )
    path = a.source_dir / f"model_{a.source_step:06d}.pt"
    h = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    source_id = h.hexdigest()
    if not any(
        x["path"] == path.name and x["sha256"] == source_id
        for x in meta["checkpoint_manifest"]["files"]
    ):
        raise ValueError("Teacher weights not verified")
    accepted = []
    for row in rows:
        if row["split"] != "train" or row["verifier"] != "exact":
            continue
        try:
            answer = generate(model, tok, row["messages"], 6)
        except InvalidAnswer:
            continue
        if answer == row["response"]:
            accepted.append(
                dict(
                    sample_id=row["sample_id"],
                    split="train",
                    source=source_id,
                    prompt_sha256=digest(row["messages"]),
                    response=answer,
                )
            )
    if not accepted:
        raise ValueError("No verified teacher targets")
    with a.output.open("x", encoding="utf8") as f:
        for row in accepted:
            print(dump(row), file=f)
    print(dump(dict(accepted=len(accepted), sha256=source_id)))


if __name__ == "__main__":
    main()
