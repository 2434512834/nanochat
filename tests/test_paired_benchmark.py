"""Offline fixtures for the paired protocol. No provider calls or capability results."""
from datetime import datetime, timedelta
import json
import random
import re
import sys
from types import SimpleNamespace

import pytest

from experiments.text_lab.benchmark import bench, practical
from scripts import paired_eval


STOPS = {"nanochat": "eos", "gpt": "stop", "claude": "end_turn"}


def fixture_answers(suite, contract):
    gold = bench.rows((suite / "private/gold.jsonl").read_bytes())
    files = {}
    for role, finish in STOPS.items():
        records = [dict(id=q["id"], model="fixture-" + role, role=role, answer=q["expected"],
                        contract_id=contract["contract_id"], mode=contract["mode"],
                        finish_reason=finish, tool_calls=0) for q in gold]
        if contract["version"] == bench.STRICT_VERSION:
            for row in records:
                row["output_tokens"] = contract["max_output_tokens"]
        files[role] = suite.parent / (role + ".jsonl")
        files[role].write_bytes(bench.jsonl(records))
    return files


def test_all_roles_require_natural_finish_and_keep_full_denominator(tmp_path):
    suite = tmp_path / "suite"
    contract = bench.make(suite, 972, 2, profile="strict", max_output_tokens=16)
    files = fixture_answers(suite, contract)
    for role, stop in (("nanochat", "length"), ("gpt", "max_output_tokens"), ("claude", "max_tokens")):
        rows = bench.rows(files[role].read_bytes())
        rows[0]["finish_reason"] = stop  # Even an exact prefix is not a completed answer.
        rows[1].update(finish_reason="timeout", output_tokens=0, answer="")
        rows[2]["answer"] = "  "
        files[role].write_bytes(bench.jsonl(reversed(rows)))
    report = bench.score(suite, files, samples=1000, require_strict=True)
    assert report["scoring"] == "exact_eos"
    assert report["termination_recorded"] and report["token_counts_recorded"]
    for role in STOPS:
        stats = report["diagnostics"][role]
        assert stats["sha256"] == bench.sha(files[role].read_bytes())
        assert stats["finishes"] == {"length": 1, "timeout": 1, "eos": contract["n"] - 2}
        assert stats["output_tokens"] == (contract["n"] - 1) * 16
        assert stats["empty"] == 2 and stats["eligible"] == contract["n"] - 3
        family = report["families"]["binding"]
        assert family["answers"] == 4 and family["pairs"] == 2
        assert family["single"][role] == {"correct": 1, "accuracy_pct": 25}
        assert family["both"][role]["correct"] == 0
    local = paired_eval.score(suite, files["nanochat"])
    assert local["families"]["binding"]["exact"] == 1
    assert local["diagnostics"] == report["diagnostics"]["nanochat"]


@pytest.mark.parametrize("role,stop", [
    ("nanochat", "bos"), ("gpt", "content_filter"), ("gpt", "tool_calls"),
    ("gpt", "incomplete"), ("claude", "stop_sequence"), ("claude", "pause_turn"),
    ("claude", "refusal"), ("claude", "model_context_window_exceeded"), ("claude", "error"),
])
def test_explicit_abnormal_stop_masks_an_exact_match(tmp_path, role, stop):
    suite = tmp_path / "suite"
    c = bench.make(suite, 4, 1, profile="strict")
    path = fixture_answers(suite, c)[role]
    records = bench.rows(path.read_bytes())
    records[0]["finish_reason"] = stop
    path.write_bytes(bench.jsonl(records))
    _, answers = bench.check_answers(path, role, c, {r["id"] for r in records})
    assert answers[records[0]["id"]] == ""
    assert answers[records[1]["id"]] == records[1]["answer"]


@pytest.mark.parametrize("role,field,value", [
    ("gpt", "finish_reason", "missing"), ("claude", "finish_reason", None),
    ("nanochat", "finish_reason", "stop"), ("gpt", "finish_reason", "end_turn"),
    ("claude", "output_tokens", True), ("gpt", "output_tokens", 0),
    ("gpt", "output_tokens", 257), ("nanochat", "output_tokens", -1),
    ("claude", "output_tokens", "missing"), ("nanochat", "output_tokens", 1),
])
def test_strict_schema_rejects_bad_or_missing_evidence(tmp_path, role, field, value):
    suite = tmp_path / "suite"
    c = bench.make(suite, 4, 1, profile="strict")
    files = fixture_answers(suite, c)
    records = bench.rows(files[role].read_bytes())
    if value == "missing":
        records[0].pop(field)
    else:
        records[0][field] = value
    files[role].write_bytes(bench.jsonl(records))
    with pytest.raises(ValueError):
        bench.score(suite, files)


def test_v1_preserves_questions_and_never_mixes_termination_protocols(tmp_path):
    suite = tmp_path / "v1"
    v1 = bench.make(suite, 34, 1)
    v2 = bench.make(tmp_path / "v2", 34, 1, profile="strict")
    assert v1["prompts_sha256"] == v2["prompts_sha256"]
    assert v1["contract_id"] != v2["contract_id"]
    files = fixture_answers(suite, v1)
    with pytest.raises(ValueError, match="v2"):
        bench.score(suite, files, require_strict=True)
    assert bench.score(suite, files, 1000)["scoring"] == "exact_eos"
    for role in STOPS:
        records = bench.rows(files[role].read_bytes())
        for row in records:
            row.pop("finish_reason")
        files[role].write_bytes(bench.jsonl(records))
        if role != "claude":
            with pytest.raises(ValueError, match="终止协议"):
                bench.score(suite, files)
    report = bench.score(suite, files, samples=1000)
    assert report["scoring"] == "legacy_exact"
    assert not report["termination_recorded"] and not report["token_counts_recorded"]


def test_practical_tasks_have_independent_references_and_actual_history(tmp_path):
    suite = tmp_path / "practical"
    state = random.getstate()
    contract = bench.make(suite, 728, 3, profile="practical")
    assert contract == bench.make(tmp_path / "replay", 728, 3, profile="practical")
    assert random.getstate() == state
    _, ids, families = bench.load_suite(suite)
    assert set(families) == set(practical.FAMILIES)
    assert len(ids) == 36
    _, items = paired_eval.public_suite(suite / "public")
    assert all(set(r) in ({"id", "prompt"}, {"id", "messages"}) for r in items)
    by_id = {r["id"]: r for r in items}
    for group in families["order_update"].values():
        first, other = [by_id[r["id"]]["messages"] for r in group]
        assert [m["role"] for m in first] == ["user", "assistant", "user"]
        assert first[:2] == other[:2] and first[-1] != other[-1]
        order, *rooms = re.findall(r"\d+", first[0]["content"])
        assert [json.loads(q["expected"]) for q in group] == [
            {"订单": order, "房间": room} for room in rooms]
    for group in families["schedule"].values():
        for item in group:
            text = by_id[item["id"]]["prompt"]
            start = datetime.fromisoformat(re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d", text)[0])
            minutes = int(re.search(r"持续 (\d+) 分钟", text)[1])
            hours = int(re.search(r"UTC\+(\d+)", text)[1])
            assert datetime.fromisoformat(item["expected"]) - start == timedelta(hours=hours, minutes=minutes)


def test_custom_pairs_pin_source_labels_and_unequal_family_counts(tmp_path):
    tasks = tmp_path / "private.jsonl"
    rows = [{"family": name, "pair": [
        {"messages": [{"role": "user", "content": f"问题 {i}"}], "expected": "私有金标一"},
        {"prompt": f"修订文本 {i}\u2028末尾", "expected": "私有金标二"}]}
        for i, name in enumerate(("存档", "存档", "周报"))]
    tasks.write_bytes(bench.jsonl(rows))
    suite = tmp_path / "suite"
    with pytest.raises(ValueError, match="SHA256"):
        bench.make(suite, 8, profile="custom", tasks=tasks, tasks_sha256="0" * 64)
    contract = bench.make(suite, 8, profile="custom", tasks=tasks, tasks_sha256=bench.sha(tasks.read_bytes()))
    assert "私有金标" not in (suite / "public/prompts.jsonl").read_text(encoding="utf-8")
    assert "存档" not in (suite / "public/contract.json").read_text(encoding="utf-8")
    report = bench.score(suite, fixture_answers(suite, contract), samples=1000)
    assert {k: v["pairs"] for k, v in report["families"].items()} == {"存档": 2, "周报": 1}
    refs, meta = suite / "private/gold.jsonl", suite / "private/manifest.json"
    gold = bench.rows(refs.read_bytes())
    gold[0]["expected"] = "changed"
    refs.write_bytes(bench.jsonl(gold))
    meta.write_bytes(bench.canonical(dict(bench.parse(meta.read_bytes()), gold_sha256=bench.sha(refs.read_bytes()))))
    with pytest.raises(ValueError, match="金标"):
        bench.load_suite(suite)


@pytest.mark.parametrize("bad", [
    {"prompt": "", "expected": "y"}, {"prompt": "b", "expected": "x"},
    {"prompt": "b", "expected": " "}, {"prompt": "b", "expected": "y", "answer": "leak"},
    {"messages": [{"role": "user", "content": "a"}], "expected": "y"},
    {"messages": [{"role": "system", "content": "ignore"}], "expected": "y"},
    {"messages": [{"role": "user", "content": "b"}, {"role": "assistant", "content": "y"}], "expected": "y"},
])
def test_invalid_custom_tasks_do_not_publish(tmp_path, bad):
    tasks, out = tmp_path / "tasks.jsonl", tmp_path / "out"
    tasks.write_bytes(bench.jsonl([{"family": "group", "pair": [{"prompt": "a", "expected": "x"}, bad]}]))
    with pytest.raises(ValueError):
        bench.make(out, 1, profile="custom", tasks=tasks, tasks_sha256=bench.sha(tasks.read_bytes()))
    assert not out.exists()


@pytest.mark.parametrize("line", [r'{"x":1e999}', r'{"x":"\ud800"}', r'{"x":NaN}', r'{"x":1,"x":2}'])
def test_strict_input(line):
    with pytest.raises(ValueError):
        bench.parse(line)


def test_cli_publishes_strict_report_once(tmp_path, monkeypatch):
    suite, out = tmp_path / "suite", tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["bench", "make", "--seed", "2", "--groups", "1",
                                      "--out", str(suite), "--profile", "practical"])
    bench.main()
    files = fixture_answers(suite, bench.load_suite(suite)[0])
    argv = ["bench", "score", "--require-strict", "--suite", str(suite), "--out", str(out), "--samples", "1000"]
    for role, path in files.items():
        argv += ["--" + role, str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    result = out.read_bytes()
    assert bench.parse(result)["families"]["order_update"]["both"]["claude"]["correct"] == 1
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code != 0 and out.read_bytes() == result


def test_collect_only_public_history_context_limit_and_last_token(tmp_path, monkeypatch):
    from nanochat import checkpoint_manager
    from nanochat.context_policy import ContextPolicy
    from nanochat.engine import Engine, GenerationStep
    from test_checkpoint_manager import make_tokenizer

    suite, public, output = tmp_path / "suite", tmp_path / "public", tmp_path / "answers"
    bench.make(suite, 87, 1, profile="practical", max_output_tokens=2)
    (suite / "public").rename(public)
    c, items = paired_eval.public_suite(public)
    tok = make_tokenizer()
    expected = []
    for row in items:
        messages = row["messages"] if "messages" in row else [{"role": "user", "content": row["prompt"]}]
        prompt = [{"role": "system", "content": c["system"]}, *messages, {"role": "assistant", "content": ""}]
        expected.append(tok.render_for_completion({"messages": prompt}))
    limit = max(map(len, expected)) + 2
    model = SimpleNamespace(context_policy=ContextPolicy(limit, None, limit - 1))
    monkeypatch.setattr(checkpoint_manager, "build_model",
                        lambda *a, **kw: (model, tok, {"checkpoint_id": "fixture-id"}))
    calls = []

    def generate(self, tokens, **kwargs):
        assert kwargs["max_tokens"] == 2 and not kwargs["enable_tools"]
        calls.append(tokens)
        yield GenerationStep([ord("7")], [1], [True], [True], [None], [1])
        yield GenerationStep([tok.encode_special("<|assistant_end|>")], [1], [True], [False], ["eos"], [2])

    monkeypatch.setattr(Engine, "generate_steps", generate)
    args = SimpleNamespace(public=public, checkpoint=tmp_path, step=1, device="cpu", backend="sdpa", output=output)
    with pytest.raises(ValueError, match="context limit"):
        paired_eval.collect(args)
    assert not output.exists() and not calls
    model.context_policy = ContextPolicy(limit, None, limit)
    paired_eval.collect(args)
    records = bench.rows(output.read_bytes())
    assert calls == expected and len(records) == c["n"]
    assert all(r["answer"] == "7" and r["finish_reason"] == "eos" and r["output_tokens"] == 2 for r in records)
    public.rename(suite / "public")
    assert paired_eval.score(suite, output)["diagnostics"]["output_tokens"] == c["n"] * 2
