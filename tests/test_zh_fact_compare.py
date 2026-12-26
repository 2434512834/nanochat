"""Validate paired inference, observed costs, selective risk and immutable inputs."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest
from test_zh_eval import _args, _Engine

from data.zh_skills.fact_binding import group
from data.zh_skills.publish import encode
from eval.fixed_scoring import fingerprint_protocol
from eval.zh_factuality import factuality_report
from eval.zh_generation import evaluate_episode
from experiments.zh_fact_compare import compare, main
from scripts.zh_eval import generation_cost, options


def _suite():
    rows = [r for i in range(3) for r in group("dev", i, seed=51)]
    return rows, sha256(b"".join(map(encode, rows))).hexdigest()


def _report(mode, *, model="fixture", bad=False, early_stop=False):
    rows, digest = _suite()
    settings = {"mode": mode, "split": "dev", "history": "self", "tasks": ["fact_binding"]}
    args = _args(mode=mode, candidates=2, refinements=1, fixed_search_budget=not early_stop)
    if mode != "free":
        settings.update(candidates=2, refinements=1, fixed_search_budget=not early_stop)
    items = []
    for row in rows:
        value = "99" if bad else row["messages"][-1]["content"]
        (item,) = evaluate_episode(row, _Engine(value, "99", "99"), args)
        if mode == "verified":
            settings["public_verifier"] = item["search"]["verifier"]
        items.append(item)
    protocol = fingerprint_protocol(
        suite_sha256=digest, tokenizer_sha256="a" * 64, checkpoint_id=model, settings=settings
    )
    return {
        "model": {"checkpoint_id": model},
        "protocol": protocol,
        "items": items,
        "cost": generation_cost(items),
        "suite": {"sha256": digest, "selected_rows": len(rows)},
        "factuality": factuality_report(rows, items),
    }


def test_fixed_candidates_cost_rejections_and_cross_mode_pairing():
    rows, digest = _suite()
    voted = _report("rerank")
    checked = _report("verified")
    assert checked["cost"]["calls"] == voted["cost"]["calls"] == 63
    assert _report("verified", early_stop=True)["cost"]["calls"] == 21
    checked["items"].reverse()
    result = compare(rows, digest, voted, checked, 0.5)
    assert result["paired"]["original_swap"]["delta"] == 1
    assert result["paired"]["coverage"]["groups"] == 3
    assert result["risk_delta"] == -1 and result["risk_bootstrap"]["ci95"] == [-1.0, -1.0]
    assert result["regression"] is None
    refused = _report("verified", bad=True)
    assert refused["cost"]["generated_tokens"] == 63 * 3
    assert all(item["search"]["action"] == "verification_block" for item in refused["items"])
    result = compare(rows, digest, _report("rerank", bad=True), refused, 0.5)
    assert not result["comparable"] and result["risk_delta"] is None and result["risk_bootstrap"] is None


def test_checkpoint_comparison_rejects_protocol_drift_and_candidate_drift(tmp_path):
    rows, digest = _suite()
    baseline, candidate = _report("free"), _report("free", model="B", bad=True)
    suite, before, after, output = [tmp_path / name for name in ("dev.jsonl", "a", "b", "paired.json")]
    suite.write_bytes(b"".join(map(encode, rows)))
    before.write_bytes(encode(baseline))
    after.write_bytes(encode(candidate))
    argv = [
        "--suite",
        str(suite),
        "--baseline",
        str(before),
        "--candidate",
        str(after),
        "--target-coverage",
        ".5",
        "--output",
        str(output),
    ]
    main(argv)
    result = json.loads(output.read_bytes())
    assert len(result["regression"]["regressed_ids"]) == len(rows)
    assert result["paired"]["answerable_accuracy"]["bootstrap_ci95"] == [-1.0, -1.0]
    with pytest.raises(FileExistsError):
        main(argv)
    with pytest.raises(ValueError, match="dev"):
        compare([dict(r, split="ood") for r in rows], digest, baseline, candidate, 0.5)
    for target in (0, -1, float("nan"), 1.1):
        with pytest.raises(ValueError, match="coverage"):
            compare(rows, digest, baseline, candidate, target)
    voted, verified = _report("rerank"), _report("verified")
    for other in (_report("verified", model="B"), _report("verified", early_stop=True)):
        with pytest.raises(ValueError):
            compare(rows, digest, voted, other, 0.5)
    changed = deepcopy(verified)
    changed["items"][0]["search"]["attempts"][1]["completion"] = "9"
    with pytest.raises(ValueError, match="candidates"):
        compare(rows, digest, voted, changed, 0.5)
    voted["items"].pop()
    with pytest.raises(ValueError, match="Missing"):
        compare(rows, digest, voted, verified, 0.5)


def test_search_budget_is_explicit_and_cost_includes_context(tmp_path):
    with pytest.raises(SystemExit):
        options(
            [
                "--suite",
                "dev",
                "--checkpoint-dir",
                "c",
                "--step",
                "1",
                "--output",
                str(tmp_path / "x"),
                "--fixed-search-budget",
            ]
        )
    record = {"generated_tokens": 6, "prompt_tokens": 8}
    cost = generation_cost(
        [
            {
                "search": {"attempts": [record, record]},
                "context_calls": 2,
                "context_generated_tokens": 5,
                "context_prefill_tokens": 12,
            },
            {"tool_trace": [record]},
            record,
        ]
    )
    assert cost == {"calls": 6, "generated_tokens": 29, "prefill_tokens": 44}


def test_unsupported_negation_does_not_prove_absence():
    from nanochat.reasoning.zh_verification import public_check

    for source in ("甲今天没登记的图书总数为7。", "甲今天登记的图书不是总数为7。"):
        check = public_check("[A] " + source + "\n甲今天登记的图书总数是多少？")
        assert check("资料不足").status == check("7").status == "uncertain"
