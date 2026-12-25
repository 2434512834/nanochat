"""Independent held-out review and evidence gate. Never launches a training job."""
from pathlib import Path

from .generation import load
from .reports import PROFILES, atomic, digest, encode, load_report, read, save, sha256


def inventory(rows, items):
    expected = [f"{r['id']}#{i + 1}" for r in rows
                for i in range(1 if r["scoring"] == "tool" else len(r["messages"]) // 2)]
    if (not expected or len(set(expected)) != len(expected)
            or [i["id"] for i in items] != expected):
        raise ValueError("Missing, duplicated or reordered held-out scores")
    for item in items:
        if item["correct"] is not None and type(item["correct"]) is not bool:
            raise ValueError("Invalid scoring decision")
        if item["correct"] is True and (item["finish_reason"] != "eos"
                                        or not item["completion"].strip() or "\ufffd" in item["completion"]):
            raise ValueError("Damaged or truncated output marked correct")
    return dict(turns=len(items), correct=sum(i["correct"] is True for i in items),
                incorrect=sum(i["correct"] is False for i in items),
                review=sum(i["correct"] is None for i in items))


def prerequisites(ctx, checkpoint_id):
    levels = read(PROFILES)["levels"]
    required = {name for i in range(6) for name in levels[str(i)]}
    observed = {}
    for path in map(Path, ctx.reports):
        data = load_report(path)
        if data["source"] != ctx.source or not data["resumable"]:
            raise ValueError(f"Stale or aggregated input report {path}")
        for row in data["results"]:
            module = row["module"]
            if module not in required or row["seed"] != ctx.seed:
                continue
            if module in observed:
                raise ValueError(f"Ambiguous evidence for {module}")
            status = row["status"]
            if status == "PASS":
                result = path.parent / row["attempt"] / "result.json"
                if (not result.resolve().is_relative_to(path.parent.resolve())
                        or sha256(result) != row["result_sha256"]):
                    raise ValueError(f"Prior result changed: {result}")
                payload = read(result)
                if payload["status"] != status:
                    raise ValueError(f"Contradictory evidence for {module}")
                if module in {"attention", "resume", "architecture", "numerics", "inference", "context"}:
                    if any(data["options"][k] != getattr(ctx, k) for k in ("profile", "dtype")):
                        raise ValueError(f"Different target profile for {module}")
                if module in {"architecture", "lifecycle", "context"} and not data["options"]["formal"]:
                    status = "PARTIAL"
                if module == "context":
                    if not payload["lengths"] or any(r["checkpoint_id"] != checkpoint_id for r in payload["lengths"]):
                        raise ValueError("Context report belongs to another model")
                if module == "capability":
                    meta = read(result.parent / "local.jsonl.meta.json")
                    if meta["model_id"] != checkpoint_id:
                        raise ValueError("Capability report belongs to another model")
                if payload.get("pending_integration"):
                    status = "PENDING INTEGRATION"
            observed[module] = dict(status=status, report=str(path))
    for name in sorted(required - observed.keys()):
        observed[name] = dict(status="NOT VERIFIED")
    return observed


def run(ctx):
    if not ctx.formal or not all((ctx.checkpoint, ctx.suite, ctx.suite_sha256, ctx.train_data)):
        return dict(status="BLOCKED", metrics={},
                    reason="Use --formal --checkpoint --suite --suite-sha256 --train-data for held-out acceptance")
    from eval.faithfulness_review import prepare
    from eval.near_overlap import scan_near_overlap
    from eval.zh_generation import evaluate_episode
    from eval.zh_scoring import load_rows, summarize
    from nanochat.checkpoint_manager import tokenizer_sha256
    from nanochat.engine import Engine

    rows = load_rows(ctx.suite, ctx.suite_sha256)
    if rows[0]["split"] not in ("test", "ood"):
        raise ValueError("Development questions cannot qualify as formal held-out evidence")
    overlap = scan_near_overlap(rows, [ctx.train_data], min_contained_chars=4)
    save(ctx.output / "overlap.json", overlap)
    if overlap["matches"]:
        return dict(status="BLOCKED", metrics=dict(overlaps=len(overlap["matches"])),
                    reason="Exact or near-overlap with the supplied training inventory")
    model, tokenizer, meta = load(ctx)
    uid = meta["checkpoint_id"]
    evidence = prerequisites(ctx, uid)
    save(ctx.output / "prerequisites.json", evidence)
    engine = Engine(model, tokenizer)
    ctx.control, ctx.history, ctx.sandbox_code, ctx.max_tool_calls = "off", "self", False, 8
    items = []
    with (ctx.output / "predictions.jsonl").open("x", encoding="utf8") as stream:
        for row in rows:
            ctx.mode = "tool" if row["scoring"] == "tool" else "free"
            for item in evaluate_episode(row, engine, ctx):
                stream.write(encode(item) + "\n")
                stream.flush()
                items.append(item)
    metrics = inventory(rows, items)
    protocol = dict(seed=ctx.seed, suite_sha256=ctx.suite_sha256, tokenizer_sha256=tokenizer_sha256(tokenizer),
                    backend=model.attention_backend, dtype=ctx.dtype, max_new_tokens=ctx.max_new_tokens,
                    source=ctx.source, history=ctx.history, max_tool_calls=ctx.max_tool_calls)
    if sha256(ctx.suite) != ctx.suite_sha256:
        raise ValueError("Suite changed during evaluation")
    protocol.update(protocol_sha256=digest(protocol), checkpoint_id=uid)
    summary = summarize(items)
    if summary["turns"] != metrics["turns"] or metrics["review"] != summary["review_required"]:
        raise ValueError("Contradictory scoring denominator")
    save(ctx.output / "held-out.json", dict(protocol=protocol, metrics=metrics, summary=summary))
    if metrics["review"]:
        review = ctx.output / "review"
        review.mkdir(mode=0o700)
        ballots, private = prepare([dict(model={"checkpoint_id": uid}, protocol=protocol,
                                         items=[item for item in items if item["correct"] is None])])
        save(review / "private.json", private)
        atomic(review / "ballot.jsonl", "".join(encode(b) + "\n" for b in ballots))
    failures = [item for item in items if item["correct"] is False]
    atomic(ctx.output / "failures.jsonl", "".join(encode(item) + "\n" for item in failures))
    unresolved = {k: v["status"] for k, v in evidence.items() if v["status"] != "PASS"}
    if failures or "FAIL" in unresolved.values():
        status = "FAIL"
    elif unresolved:
        status = "BLOCKED"
    elif metrics["review"]:
        status = "PARTIAL"
    else:
        status = "PASS"
    return dict(status=status, metrics=metrics, checkpoint_id=uid, unresolved=unresolved,
                reason="See held-out.json and prerequisites.json")
