"""Generate training candidates and admit independently scored responses for RFT/DPO."""
import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.admission import required_text, prompt_key
from scripts.dialogue_zh import corpus
from scripts.daily_zh import dump
from scripts.kd_generate import generate, InvalidAnswer
from scripts.post_train import digest, read_rows


def candidates(source, step, device, n):
    if n < 2:
        raise ValueError("Need at least two attempts")
    model, tok, meta = build_model(source, step, torch.device(device), "eval")
    for row in corpus()["train"]:
        seen = set()
        for i in range(n):
            try:
                text = generate(model, tok, row["prompt"], 192, temperature=0.8, seed=42+i)
            except InvalidAnswer:
                continue
            key = prompt_key(text)
            if key in seen:
                continue
            seen.add(key)
            item = dict(group_id=row["group_id"], prompt=row["prompt"], response=text,
                        generator=meta["checkpoint_id"])
            yield dict(**item, candidate_id=digest(item))


def admit(items, reviews, output):
    allowed = {r["group_id"]: r for r in corpus()["train"]}
    by_id = {r["candidate_id"]: r for r in reviews}
    if len(by_id) != len(reviews) or set(by_id) != {c["candidate_id"] for c in items} or len(items) != len(reviews):
        raise ValueError("Need exactly one review per candidate")
    groups, seen = {}, set()
    for item in items:
        cid = item["candidate_id"]
        group = item["group_id"]
        if (group not in allowed or item["prompt"] != allowed[group]["prompt"]
                or digest({k: v for k, v in item.items() if k != "candidate_id"}) != cid):
            raise ValueError("Changed candidate or non-training prompt")
        key = group, prompt_key(item["response"])
        if key in seen:
            raise ValueError("Duplicate response")
        seen.add(key)
        review = by_id[cid]
        judge = required_text(review["reviewer"], "reviewer")
        required_text(review["reason"], "reason")
        scores = [review[k] for k in ("correct", "natural", "relevant", "safe")]
        if judge == item["generator"] or any(type(s) is not bool for s in scores):
            raise ValueError("Expected independent reviewer and boolean verdicts")
        groups.setdefault(group, []).append((sum(scores), cid, item))
    rft, pairs = [], []
    for group, ranked in groups.items():
        ranked.sort()
        score, cid, best = ranked[-1]
        if score != 4:
            continue
        common = dict(group_id=group, candidate_id=cid, reviewer=by_id[cid]["reviewer"])
        rft.append(dict(**common, messages=best["prompt"] + [dict(role="assistant", content=best["response"])]))
        negative = next((r for r in reversed(ranked) if r[0] < 4), None)
        if negative:
            pairs.append(dict(**common, prompt=best["prompt"], chosen=best["response"],
                              rejected=negative[2]["response"], rejected_id=negative[1]))
    if not rft:
        raise ValueError("No approved responses")
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "rft.jsonl", rft)
    if pairs:
        dump(output / "dpo.jsonl", pairs)
    dump(output / "reviews.jsonl", reviews)
    print(json.dumps(dict(approved_groups=len(rft), preference_pairs=len(pairs))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--source-step", type=int)
    p.add_argument("--attempts", type=int)
    p.add_argument("--device")
    p.add_argument("--candidates")
    p.add_argument("--reviews")
    p.add_argument("--revision-data", type=Path,
                   help="Published Chinese curriculum. Review train rewrites, with optional --candidates drafts.")
    a = p.parse_args(argv)
    if a.revision_data:
        if any(x is not None for x in (a.reviews, a.source_dir, a.source_step, a.attempts, a.device)):
            p.error("--revision-data accepts only an output and optional candidate file")
        from data.zh_skills.revision import publish_revisions
        report = publish_revisions(a.revision_data, a.output, a.candidates)
        print(json.dumps(report, ensure_ascii=False))
    elif a.reviews and a.candidates and not a.source_dir:
        admit(read_rows(a.candidates, {}), read_rows(a.reviews, {}), a.output)
    elif a.source_dir and a.source_step is not None and not (a.reviews or a.candidates):
        rows = list(candidates(a.source_dir, a.source_step, a.device if a.device is not None else "cpu",
                               a.attempts if a.attempts is not None else 4))
        if not rows:
            p.error("No complete candidate responses")
        dump(a.output, rows)
    else:
        p.error("Pass --revision-data, a source checkpoint, or both candidates and reviews")


if __name__ == "__main__":
    main()
