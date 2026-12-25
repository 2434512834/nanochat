"""Synthetic files are for report format and evidence integrity checks only."""

import csv
import json

import pytest

from data.parquet.quality import sha256_file
from nanochat.training_ops.report import build_report


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def attempt(root, name, *, finished=True, updates=1, offset=0):
    identity = dict(run_id="run", attempt_id=name, phase="sft")
    folder = root / "run_records" / "run" / name
    folder.mkdir(parents=True)
    write(folder / "manifest.json", dict(identity, effective_config={"api_key": "do-not-publish"}))
    rows = [dict(event="started", step=None)]
    rows.extend(dict(event="update", step=i + 1 + offset, window_ce=1. / (i + 1),
                     nominal_tokens=10, valid_targets=4, step_seconds=.5, learning_rates=[.001])
                for i in range(updates))
    step = updates + offset
    rows.append(dict(event="health", step=step, metrics={"loss": .6, "gradient_norm": .9},
                     sample={"layer.0.residual.rms": .3, "group.attention.update_ratio": .01},
                     alerts=[{"metric": "loss", "reason": "<script>oops()</script>"}]))
    if finished:
        rows.append(dict(event="finished", step=step, status="complete", committed_targets=4 * step))
    log = folder / "events.jsonl"
    log.write_text("".join(json.dumps(dict(identity, sequence=i, **row)) + "\n" for i, row in enumerate(rows)))
    return log


def test_report_has_no_external_assets_and_separates_attempts(tmp_path):
    run, out = tmp_path / "run", tmp_path / "report"
    attempt(run, "one", finished=False)
    attempt(run, "two", offset=1)
    write(run / "meta_000002.json", dict(step=2, sft_source_target_share={"chat": .75, "code": .25},
                                        checkpoint_id="id", checkpoint_manifest={"files": [{"size": 42}]}))
    write(run / "decision-1.json", dict(passed=False, candidate={"domain_regressions": {"0": ["math"]}}))
    write(run / "capabilities-1.json",
          dict(results={"test": dict(protocol="protocol-v1", score=.25, regression=.1)}))
    write(run / "preflight.json", dict(sft=dict(distribution={"A": {}}, source_audit={"quality": {"status": "READY"}})))
    report = build_report(run, out, comparison={"comparable": False})
    assert report["status"] == "PARTIAL"
    sections = report["sections"]
    assert [e["data"]["observed"]["valid_targets"] for e in sections["summary"]] == [4, 4]
    assert len(sections["final"]) == 1
    assert sections["checkpoints"][0]["data"]["declared_bytes"] == 42
    assert sections["checkpoints"][0]["data"]["integrity"] == "NOT VERIFIED"
    assert sections["quality"][0]["data"]["status"] == "READY"
    assert not sections["comparison"][0]["data"]["comparable"]
    html = (out / "report.html").read_text(encoding="utf8")
    assert "逐层 RMS" in html and "<svg" in html and "stage.regression" in html
    assert "do-not-publish" not in html and "<script" not in html and "https://" not in html
    assert "&lt;script&gt;" in html
    assert (out / "report.md").stat().st_size > 0
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert all(sha256_file(out / name) == digest for name, digest in manifest["files"].items())
    with pytest.raises(FileExistsError):
        build_report(run, out)


def test_series_preview_preserves_extrema_csv_keeps_every_observation(tmp_path):
    run, out = tmp_path / "run", tmp_path / "report"
    attempt(run, "single", updates=2200)
    report = build_report(run, out)
    ce = next(s for s in report["series"] if s["metric"] == "update.window_ce")
    assert len(ce["points"]) <= 512
    assert ce["points"][0] == (1, 1.) and ce["points"][-1] == (2200, 1. / 2200)
    with (out / "report.csv").open(encoding="utf8", newline="") as stream:
        assert sum(r["metric"] == "update.window_ce" for r in csv.DictReader(stream)) == 2200


def test_partial_last_line_cannot_count_as_an_update(tmp_path):
    run = tmp_path / "run"
    path = attempt(run, "inflight", finished=False)
    with path.open("ab") as stream:
        stream.write(b'{"event":"update","step":2')
    report = build_report(run, tmp_path / "partial")
    assert report["status"] == "PARTIAL"
    assert report["sections"]["summary"][0]["data"]["updates"] == 1
    assert report["sections"]["final"] == []


@pytest.mark.parametrize("damage", ["identity", "step", "NaN", "duplicate_key", "sequence"])
def test_corrupt_event_does_not_publish(tmp_path, damage):
    run, out = tmp_path / "run", tmp_path / "report"
    path = attempt(run, "single", updates=2)
    lines = path.read_text().splitlines()
    row = json.loads(lines[2])
    if damage == "identity":
        row["attempt_id"] = "other"
    elif damage == "step":
        row["step"] = 1
    elif damage == "NaN":
        row["window_ce"] = float("nan")
    elif damage == "sequence":
        row["sequence"] = 18
    lines[2] = json.dumps(row)
    if damage == "duplicate_key":
        lines[2] = '{"event":"update",' + lines[2][1:]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        build_report(run, out)
    assert not out.exists()


def test_no_report_for_fixture_only_or_empty_root(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ValueError):
        build_report(run, tmp_path / "empty")
    write(run / "eval-1-0.json", {"fixture": True, "scoring": {"accuracy": 1}})
    with pytest.raises(ValueError):
        build_report(run, tmp_path / "fixture")
