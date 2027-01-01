"""Contracts for the offline supervisor. No real training in these tests."""
import csv
import json
from types import SimpleNamespace

import pytest

from scripts.validation import acceptance, preflight, reports, runner
from scripts.validation.__main__ import main, options
from scripts.validation.generation import LocalGenerator, selection


def test_opt_in(capsys, tmp_path):
    out = tmp_path / "dry"
    assert main(["--dry-run", "--level", "5,6", "--contexts", "all",
                 "--profile", "3090", "--output", str(out)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["modules"] == ["stability", "acceptance"]
    assert plan["contexts"] == [2048, 4096, 8192, 12288, 32768, 65536, 131072, 262144, 524288, 1048576]
    assert plan["device"] == "cuda" and plan["vram_gib"] < 24 and not plan["start_training"]
    assert plan["status"] == "NOT VERIFIED" and not out.exists()
    assert options(["--level", "2", "--module", "architecture", "--module", "unit"]).modules == [
        "architecture", "numerics", "inference", "unit"]


@pytest.mark.parametrize("params", [
    "--module bogus", "--level 12", "--level 0 --seeds 1,1", "--seed -1", "--seed 4294967296",
    "--timeout 0", "--disk-gib inf", "--vram-gib nan", "--profile 4060ti --vram-gib 24",
    "--start-training --level 5", "--formal --start-training --module resume",
    "--formal --start-training --level 5 --events other", "--resume", "--summary",
    "--context-update --module context", "--module native-context --contexts 1m",
    "--train-steps 0", "--lengths 64,64", "--max-loss nan", "--recover DIR",
])
def test_cli_rejects_ambiguous_or_unsafe_options(params):
    with pytest.raises(SystemExit):
        options(params.split())


def test_preflight_budget_is_a_gate(tmp_path):
    args = options(["--output", str(tmp_path), "--disk-gib", "0", "--estimate-seconds", "20", "--timeout", "19"])
    with pytest.raises(RuntimeError, match="duration|runtime"):
        preflight.check_resources(args)
    args.timeout = 20
    assert preflight.check_resources(args)["estimated_seconds"] == 20


def test_offline_and_cpu_visibility(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "64")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    env = runner.environment(dict(seed=9, vram_gib=0, device="cpu"))
    assert "WORLD_SIZE" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["PYTHONHASHSEED"] == "9"
    assert env["NANOCHAT_OFFLINE"] == env["HF_HUB_OFFLINE"] == "1"


def test_selection_binds_exact_file(tmp_path):
    model = tmp_path / "model_000012.pt"
    model.write_bytes(b"fixture")
    assert selection(model) == (tmp_path, 12)
    alias = tmp_path / "model_000013.pt"
    alias.symlink_to(model)
    with pytest.raises(FileNotFoundError):
        selection(alias)
    bad = tmp_path / "model_12.pt"
    bad.touch()
    with pytest.raises(ValueError):
        selection(bad)


def test_render_excludes_target_and_never_truncates():
    calls = []

    def render(conversation, max_tokens):
        calls.append((conversation, max_tokens))
        return [2]

    gen = LocalGenerator.__new__(LocalGenerator)
    gen.tokenizer = SimpleNamespace(render_for_completion=render)
    messages = [{"role": "user", "content": "写一句话"}]
    assert gen.render(messages) == [2]
    assert calls == [({"messages": [*messages, {"role": "assistant", "content": ""}]}, None)]
    with pytest.raises(ValueError):
        gen.render([*messages, {"role": "assistant", "content": "答案"}])


@pytest.mark.parametrize("name", ["configs/training/d32_formal.json", "data/examples/rewards.example.jsonl",
                                  "configs/experiments/recipe.yaml", "experiments/dsa/candidate.patch",
                                  "tests/regression.sh", "data/knowledge_zh.json"])
def test_source_id_binds_validation_dependencies(tmp_path, monkeypatch, name):
    monkeypatch.setattr(reports, "ROOT", tmp_path)
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{}")
    previous = reports.source_id()
    path.write_bytes(b"[]")
    assert reports.source_id() != previous
    path.write_bytes(b"{}")
    assert reports.source_id() == previous


def test_journal_resume_and_invalidation(tmp_path, monkeypatch):
    commands, source = [], ["v1"]
    out = tmp_path / "run"
    input_file = tmp_path / "answers.jsonl"
    input_file.write_text("first")
    args = ["--module", "unit,numerics,architecture", "--answers", str(input_file), "--output", str(out)]
    monkeypatch.setattr(runner, "source_id", lambda: source[0])
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)

    def execute(ctx, directory):
        commands.append(ctx["module"])
        state = "FAIL" if len(commands) == 2 else "PASS"
        result = dict(status=state, metrics=dict(n=len(commands)))
        reports.save(directory / "result.json", result)
        return dict(result, result_sha256=reports.sha256(directory / "result.json"))

    monkeypatch.setattr(runner, "supervise", execute)
    assert runner.run(options(args)) == 1
    prior = reports.load_report(out / "report.json")
    assert [r["status"] for r in prior["results"]] == ["PASS", "FAIL", "NOT VERIFIED"]
    assert len((out / "failures.jsonl").read_text().splitlines()) == 2
    with pytest.raises(FileExistsError):
        runner.run(options(args))
    assert runner.run(options([*args, "--resume"])) == 0
    assert commands == ["unit", "numerics", "numerics", "architecture"]
    assert len(list(out.glob("numerics-*/result.json"))) == 2
    with (out / "results.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
    current = reports.load_report(out / "report.json")
    assert reports.comparison(current, prior)[1]["delta"] == {"n": 1}
    for revision, content in (("v2", "first"), ("v1", "changed")):
        source[0] = revision
        input_file.write_text(content)
        with pytest.raises(ValueError, match="changed"):
            runner.run(options([*args, "--resume"]))
    source[0] = "v1"
    input_file.write_text("first")
    (out / prior["results"][0]["attempt"] / "result.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="evidence"):
        runner.run(options([*args, "--resume"]))


def test_invalid_report_inventory_and_duplicates(tmp_path):
    path = tmp_path / "report.json"
    invalid = dict(schema=reports.SCHEMA, results=[runner.row("unit", 42)] * 2,
                   plan=["42/unit", "42/unit"], status="NOT VERIFIED")
    reports.save(path, {**invalid, "sha256": reports.digest(invalid)})
    with pytest.raises(ValueError, match="inventory"):
        reports.load_report(path)
    for raw in ('{"status":"PASS","status":"FAIL"}', '{"rate":NaN}', '{"rate":1e999}'):
        path.write_text(raw)
        with pytest.raises(ValueError):
            reports.read(path)


def test_summary_never_converts_missing_evidence_to_success():
    assert reports.overall([dict(status="PASS"), dict(status="SKIP")]) == "PARTIAL"
    assert reports.overall([dict(status="BLOCKED"), dict(status="FAIL")]) == "FAIL"
    with pytest.raises(ValueError):
        reports.overall([])
    with pytest.raises(ValueError):
        reports.overall([dict(status="ok")])


def test_held_out_denominator():
    cases = [dict(id="a", scoring="review", messages=[{}, {}, {}, {}]),
             dict(id="b", scoring="tool", messages=[{}, {}, {}, {}])]
    outputs = [dict(id="a#1", correct=None), dict(id="a#2", correct=False),
               dict(id="b#1", correct=True, finish_reason="eos", completion="ok")]
    assert acceptance.inventory(cases, outputs) == dict(turns=3, correct=1, incorrect=1, review=1)
    for rows in (outputs[:2], outputs + outputs, outputs[::-1],
                 [*outputs[:2], dict(outputs[2], correct=1)],
                 [*outputs[:2], dict(outputs[2], finish_reason="length")]):
        with pytest.raises(ValueError):
            acceptance.inventory(cases, rows)
