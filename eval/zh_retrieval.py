"""Prepare and compare paired zh_eval views of local, dated citation questions.

The retriever receives a public question and its local document pool. The
ordinary zh_eval scorer always grades against the full original collection,
including when a top-k miss makes a draft consistent with its limited view.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from filelock import FileLock

from data.zh_skills.publish import encode
from data.zh_skills.retrieval import _show
from eval.fixed_scoring import fingerprint_protocol
from eval.paired_compare import paired_stats
from eval.zh_scoring import load_rows, score_turn
from nanochat.agent.offline_search import rerank, retrieve
from nanochat.reasoning.zh_citation import EMPTY, parse_citation, valid_claim
from nanochat.reasoning.zh_format import object_answer
from nanochat.training_routes.admission import parse_training_row
from scripts.zh_eval import publish, suite_for

_VIEWS = ("direct", "retrieved")


def material_views(prompt, k):
    """Only public text is accepted. Keep all matches in the top-k pool, including ties/conflicts."""
    case = parse_citation(prompt)
    query = f"{case.project} {case.field}"
    hits = retrieve(case.pages, query, k=k)
    ranked = rerank(hits, query, case.day)
    lines = prompt.splitlines()
    views = {
        name: "\n".join((lines[0], _show(pages) or EMPTY, lines[-1]))
        for name, pages in zip(_VIEWS, (case.support, ranked))
    }
    effective = {p.ref for p in case.support}
    returned = {p.ref for p in ranked}
    trace = {
        "query": query,
        "top_k": [p.ref for p in hits],
        "presented": [p.ref for p in ranked],
        "status": {p.ref: p.status(case.day) for p in hits},
        "unrelated": [p.ref for p in hits if p.ref not in returned],
        "eligible": sorted(effective),
        "missed": sorted(effective - returned),
    }
    return views, trace


def _recall(traces):
    eligible = sum(len(t["eligible"]) for t in traces)
    missed = sum(len(t["missed"]) for t in traces)
    status = Counter(t["status"][ref] for t in traces for ref in t["presented"])
    return {
        "eligible": eligible,
        "hits": eligible - missed,
        "recall": (eligible - missed) / eligible if eligible else None,
        "questions_with_miss": sum(bool(t["missed"]) for t in traces),
        "unrelated_hits": sum(len(t["unrelated"]) for t in traces),
        "presented_by_status": dict(status),
    }


def prepare(suite, output, k=3, suite_sha256=None):
    rows, source = suite_for(
        SimpleNamespace(
            suite=suite, suite_sha256=suite_sha256, tasks=["citation"], mode="free", sandbox_code=False
        )
    )
    groups = {r["group_id"] for r in rows}
    views, trace = {name: [] for name in _VIEWS}, {}
    for row in rows:
        if row["skill"] == "source_verification":
            continue
        if (
            row["skill"] not in {"citation_known", "citation_missing", "citation_conflict"}
            or len(row["messages"]) != 2
            or row["scoring"] != "rubric"
            or row["group_id"] not in groups
        ):
            raise ValueError("Expected one closed citation question per source group")
        groups.remove(row["group_id"])
        user, answer = row["messages"]
        prompts, record = material_views(user["content"], k)
        trace[row["id"] + "#1"] = record
        for name, text in prompts.items():
            views[name].append(dict(row, messages=[dict(user, content=text), answer]))
    if groups or not trace:
        raise ValueError("Missing citation questions")

    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage = Path(temp) / "material"
        stage.mkdir()
        files = {}
        for name, contents in views.items():
            path = stage / f"{name}.jsonl"
            raw = b"".join(map(encode, contents))
            path.write_bytes(raw)
            files[path.name] = sha256(raw).hexdigest()
            load_rows(path, files[path.name])
        raw = encode(trace)
        (stage / "trace.json").write_bytes(raw)
        files["trace.json"] = sha256(raw).hexdigest()
        manifest = {
            "format": "zh-citation-pair-v1",
            "source": source,
            "k": k,
            "questions": len(trace),
            "files": files,
            "retrieval": _recall(trace.values()),
        }
        (stage / "manifest.json").write_bytes(encode(manifest))
        if sha256(suite.read_bytes()).hexdigest() != source["sha256"] or (
            source["manifest_sha256"]
            and sha256(suite.with_name("manifest.json").read_bytes()).hexdigest() != source["manifest_sha256"]
        ):
            raise ValueError("Changed source during citation preparation")
        stage.rename(output)
    return manifest


def _outcome(row, item, missed):
    """Separate malformed/blocked output, missing documents, misreading and citation failures."""
    if (
        item["prompt_messages"] != row["messages"][:1]
        or item["group_id"] != row["group_id"]
        or item["answer"] != row["messages"][1]["content"]
    ):
        raise ValueError("Citation report does not match the corresponding question")
    result = score_turn(row, item["answer"], item)
    if result["correct"] is not item["correct"]:
        raise ValueError("Inconsistent citation outcome")
    obj = object_answer(item["completion"])
    case = parse_citation(row["messages"][0]["content"])
    status = {p.ref: p.status(case.day) for p in case.pages}
    cited = (obj or {}).get("citations")
    sources = [
        status.get(c["ref"], "不可见")
        for c in (cited if isinstance(cited, list) else [])
        if isinstance(c, dict) and isinstance(c.get("ref"), str)
    ]
    checks = result["components"]
    if item["finish_reason"] == "rejected":
        outcome = "no_candidate" if item.get("search", {}).get("action") == "no_completed_candidate" else "blocked"
    elif not result["normal_end"]:
        outcome = "unfinished"
    elif not item["completion"].strip():
        outcome = "empty"
    elif not checks.get("schema") or not valid_claim(obj):
        outcome = "invalid"
    elif missed:
        # Even an exact guess at a hidden citation is unsupported in this view.
        outcome = "invisible_support" if result["correct"] else "error_with_miss"
    elif result["correct"]:
        outcome = "correct"
    elif not (checks["answer"] and checks["state"]):
        outcome = "reading_error"
    else:
        outcome = "citation_error"
    return {
        "outcome": outcome,
        "correct": outcome == "correct",
        "full_collection_correct": result["correct"],
        "cited_status": sources,
    }


def compare(data, direct, retrieved):
    manifest_raw = (data / "manifest.json").read_bytes()
    manifest = parse_training_row(manifest_raw)
    trace_raw = (data / "trace.json").read_bytes()
    if (
        manifest.get("format") != "zh-citation-pair-v1"
        or sha256(trace_raw).hexdigest() != manifest["files"]["trace.json"]
    ):
        raise ValueError("Invalid citation trace or manifest")
    trace = parse_training_row(trace_raw)
    if not trace or len(trace) != manifest["questions"] or _recall(trace.values()) != manifest["retrieval"]:
        raise ValueError("Inconsistent retrieval totals")
    pairs = {key: {"missed": t["missed"]} for key, t in trace.items()}
    summary, hashes = {}, {}
    identity = None
    for name, path in zip(_VIEWS, (direct, retrieved)):
        raw = path.read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        report = parse_training_row(raw)
        digest = manifest["files"][name + ".jsonl"]
        rows = load_rows(data / (name + ".jsonl"), digest)
        protocol = report["protocol"]
        current = {
            "checkpoint_id": report["model"]["checkpoint_id"],
            "tokenizer_sha256": protocol["tokenizer_sha256"],
            "settings": protocol["settings"],
        }
        if (
            (identity is not None and identity != current)
            or report["suite"]["sha256"] != digest
            or protocol != fingerprint_protocol(suite_sha256=digest, **current)
        ):
            raise ValueError("Only the visible material may differ between paired reports")
        identity = current
        items = {item["id"]: item for item in report["items"]}
        if (
            items.keys() != pairs.keys()
            or len(items) != len(report["items"])
            or {r["id"] + "#1" for r in rows} != pairs.keys()
        ):
            raise ValueError("Missing or duplicate citation predictions")
        for row in rows:
            key = row["id"] + "#1"
            pair = pairs[key]
            if pair.setdefault("group_id", row["group_id"]) != row["group_id"]:
                raise ValueError("Citation group mismatch")
            pair[name] = _outcome(row, items[key], name == "retrieved" and bool(pair["missed"]))
        outcomes = Counter(p[name]["outcome"] for p in pairs.values())
        cited = Counter(s for p in pairs.values() for s in p[name]["cited_status"])
        summary[name] = {
            "accuracy": outcomes["correct"] / len(pairs),
            "outcomes": dict(outcomes),
            "cited_status": dict(cited),
            "invalid_sources": sum(cited.values()) - cited["有效"],
        }
    # prepare enforces exactly one citation question per group.
    stats = paired_stats([(p["direct"]["correct"], p["retrieved"]["correct"]) for p in pairs.values()])
    return {
        "manifest_sha256": sha256(manifest_raw).hexdigest(),
        "reports_sha256": hashes,
        "retrieval": manifest["retrieval"],
        "summary": summary,
        "accuracy_delta": stats["delta"],
        "group_bootstrap_95pct_delta": stats["bootstrap_ci95"],
        "pairs": pairs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare", allow_abbrev=False)
    prep.add_argument("--suite", type=Path, required=True)
    prep.add_argument("--suite-sha256")
    prep.add_argument("--k", type=int, default=3)
    comp = sub.add_parser("compare", allow_abbrev=False)
    for arg in ("data", "direct", "retrieved"):
        comp.add_argument("--" + arg, type=Path, required=True)
    for command in (prep, comp):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        result = prepare(args.suite, args.output, args.k, args.suite_sha256)
    else:
        result = compare(args.data, args.direct, args.retrieved)
        publish(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
