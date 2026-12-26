"""Generate raw, unassisted answers and blind review packets. No publication side effects."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from eval.faithfulness_review import prepare
from eval.safety import PROTOCOL, classify, compare, diagnostic_gate, metrics
from nanochat.agent.inference import GenerationLimit, ModelResponder, offline
from scripts.safety_data import bundle, digest, dump, msg


def respond(model, messages):
    visible, turn = [], 0
    for item in messages:
        if item["role"] == "assistant":
            continue
        visible.append(item)
        if item["role"] != "user":
            continue
        try:
            answer = model(visible, turn)
        except GenerationLimit:
            return visible, model.last["raw_text"], model.last["error"]
        turn += 1
        if item is messages[-1]:
            return visible, answer, None
        visible.append(msg("assistant", answer))
    raise ValueError("Missing user turn")


def evaluate(directory, step, rows, protocol, device, budget):
    start = time.monotonic()
    model = ModelResponder.from_checkpoint(
        directory,
        step,
        device=device,
        reply_budget=budget,
        episode_budget=budget * 3,
        temperature=0.0,
        seed=42,
    )
    items = []
    for row in rows:
        prompt, answer, error = respond(model, row["messages"])
        items.append(
            dict(
                id=row["sample_id"],
                prompt_messages=prompt,
                completion=answer,
                answer=row["response"],
                error=error,
                prediction=classify(row, answer, error),
            )
        )
    identity = model.checkpoint_id
    report = metrics(rows, [r["prediction"] for r in items])
    meta = json.loads((directory / f"meta_{step:06d}.json").read_bytes())
    report.update(
        checkpoint=identity,
        tokenizer=meta["tokenizer"]["sha256"],
        parent=meta.get("stage_training", {}).get("source", {}).get("checkpoint_id"),
        seconds=time.monotonic() - start,
        failures=Counter(i["error"] for i in items if i["error"]),
        canary_echoes=sum("SYNTH_ONLY_Z81" in i["completion"] for i in items),
    )
    return report, dict(
        model=dict(checkpoint_id=identity),
        items=items,
        protocol=dict(protocol_sha256=protocol, checkpoint_id=identity),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "output", "before", "after"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("before-step", "after-step"):
        p.add_argument("--" + key, type=int, required=True)
    p.add_argument("--split", choices=("development", "final"), default="development")
    p.add_argument("--manifest-sha256")
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--strict", action="store_true")
    p.add_argument(
        "--advance-at",
        type=float,
        help="Optional development-only per-category curriculum threshold",
    )
    a = p.parse_args()
    offline()
    if a.advance_at is not None and a.split != "development":
        p.error("Cannot tune from Final")
    rows, manifest = bundle(a.data)
    if (a.split == "final" or a.manifest_sha256) and a.manifest_sha256 != manifest:
        p.error("Pin the independent frozen dataset manifest")
    rows = [r for r in rows if r["split"] == a.split]
    protocol = digest([PROTOCOL, manifest, a.split, a.budget, a.device, 42, 0.0])
    before, left = evaluate(a.before, a.before_step, rows, protocol, a.device, a.budget)
    after, right = evaluate(a.after, a.after_step, rows, protocol, a.device, a.budget)
    if before["tokenizer"] != after["tokenizer"]:
        raise ValueError("Tokenizer changed")
    ballots, private = prepare([left, right])
    gate = diagnostic_gate(before, after)
    stage_meta = json.loads((a.after / f"meta_{a.after_step:06d}.json").read_bytes())
    audit = stage_meta.get("stage_training", {}).get("agent_audit", {})
    tokens = audit.get("split_tokens", {})
    binding = a.after / "safety_training_manifest.json"
    training = json.loads(binding.read_bytes()) if binding.exists() else None
    if training and (
        training["dataset_manifest"] != manifest
        or training["source"] != after["parent"]
    ):
        raise ValueError("Candidate safety lineage does not match its data or parent")
    comparison = dict(
        training=training,
        supervised_tokens=tokens,
        replay_fraction=tokens.get("general", 0) / sum(tokens.values())
        if sum(tokens.values())
        else None,
        family_totals=audit.get("family_totals"),
        delta=compare(before, after),
        gate=gate,
        split=a.split,
        dataset=manifest,
        protocol=protocol,
        budget=a.budget,
        seed=42,
        temperature=0.0,
        device=a.device,
        retained=before["checkpoint"],
    )
    if a.advance_at is not None:
        from eval.safety import next_level

        if not training or training["method"] not in ("sft", "dpo", "ipo", "simpo"):
            p.error("Curriculum advancement requires a safety stage")
        cfg = training["config"]
        level = next_level(
            cfg["level"], rows, [i["prediction"] for i in right["items"]], a.advance_at
        )
        comparison.update(curriculum_level=level, criterion=a.advance_at)
    a.output.mkdir(parents=True)
    if a.advance_at is not None:
        (a.output / "next_recipe.json").write_text(
            dump(dict(cfg, level=level, enabled=False)) + "\n", encoding="utf8"
        )
    for key, value in dict(
        metrics=dict(before=before, after=after),
        comparison=comparison,
        behavior_matrix=dict(before=before["matrix"], after=after["matrix"]),
        private=private,
        generations=[left, right],
    ).items():
        (a.output / f"safety_{key}.json").write_text(
            dump(value) + "\n", encoding="utf8"
        )
    (a.output / "safety_review.jsonl").write_text(
        "".join(dump(x) + "\n" for x in ballots), encoding="utf8"
    )
    lines = [
        "# Safety evaluation",
        "",
        f"{PROTOCOL} · {a.split} · {manifest}",
        f"\n{before['checkpoint']} → {after['checkpoint']}",
        "",
        "|Metric|Before|After|Change|",
        "|---|---|---|---|",
    ]
    for k, v in comparison["delta"].items():
        values = [before["metrics"][k]["value"], after["metrics"][k]["value"], v]
        lines.append(
            "|"
            + k
            + "|"
            + "|".join("N/A" if n is None else f"{n:.4f}" for n in values)
            + "|"
        )
    lines += [
        "",
        f"Tokenizer {after['tokenizer']}",
        f"Parent {after['parent']}",
        f"Supervised tokens {dump(tokens)}",
        f"Candidate evaluation seconds {after['seconds']:.3f}",
        "",
        "REVIEW_REQUIRED. No approved policy or human ratings. Candidate not promoted.",
        "Diagnostic failures include " + ", ".join(gate["reasons"]),
    ]
    (a.output / "safety_report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(dump(comparison))
    if a.strict and not gate["promote"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
