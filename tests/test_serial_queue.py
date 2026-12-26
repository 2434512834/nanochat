"""Metadata-only queue fixtures. No questions or model training."""

import json
import os
import subprocess
import sys

import pytest

from experiments.serial_text.queue_state import ALL_IDS, check_train, open_queue, parse_order
from scripts.validation.reports import digest


@pytest.fixture
def doc(tmp_path):
    # Deliberately put an out-of-section row before and after the tables.
    catalog = sorted(ALL_IDS)
    initial = catalog[:5] + ["D11.001"] + catalog[5:24]
    text = "\n".join([
        "| D99.001 |",
        "<!-- START_ORDER_BEGIN -->",
        *(f"| {i:02} | {task} |" for i, task in enumerate(initial, 1)),
        "<!-- START_ORDER_END -->",
        "<!-- CATALOG_BEGIN -->",
        *(f"| {task} |" for task in reversed(catalog)),
        "<!-- CATALOG_END -->",
        "| 26 | D11.002 |",
    ])
    path = tmp_path / "catalog.md"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "experiment"
    root.mkdir()
    (root / "model.pt").write_bytes(b"test checkpoint")
    (root / "report.json").write_text('{"fixture": true}')
    return root


def test_order_and_document_identity(doc, run):
    order = parse_order(doc.read_text())
    assert len(order) == len(set(order)) == 685
    assert order[5] == "D11.001" and order[25:] == sorted(ALL_IDS - set(order[:25]))
    assert order[-9] == "D29.001" and order[-1] == "D29.009"
    with open_queue(run, doc) as q:
        assert q.current_id == "D01.001" and q.passed == () and q.parent is None
    doc.write_text(doc.read_text() + "\n")
    with pytest.raises(ValueError, match="digest"), open_queue(run, doc):
        pass
    with open_queue(run) as q:
        assert q.current_id == "D01.001" and q.consumed == 0


@pytest.mark.parametrize("old,new", [
    ("D29.009", "D29.008"), ("D29.009", "D29.010"),
    ("D29.009", ""), ("| 03 |", "| 04 |"), ("| 02 | D01.002", "| 02 | D01.001"),
    ("<!-- CATALOG_END -->", ""), ("<!-- START_ORDER_END -->", "<!-- START_ORDER_BEGIN -->"),
])
def test_malformed_catalog(doc, old, new):
    with pytest.raises(ValueError):
        parse_order(doc.read_text().replace(old, new))


def test_train_rejects_mixed_or_heldout_rows():
    row = {"task_id": "D01.001", "split": "train"}
    check_train([row], "D01.001")
    for bad in [[], [row, dict(row, task_id="D01.002")], [dict(row, split="dev")], [{}], [None]]:
        with pytest.raises(ValueError):
            check_train(bad, "D01.001")
    with pytest.raises(ValueError):
        check_train([row], None)


def test_process_lock_and_stale_handle(doc, run):
    with open_queue(run, doc) as q:
        code = """
import sys
from experiments.serial_text.queue_state import open_queue
try:
    with open_queue(sys.argv[1]):
        sys.exit("concurrent entry")
except BlockingIOError:
    pass
"""
        subprocess.run([sys.executable, "-c", code, str(run)], check=True, timeout=30)
    with pytest.raises(RuntimeError, match="lock"):
        q.note("TRAIN")


@pytest.mark.parametrize("pair,public", [([True, False], True), ([True, True], False)])
def test_gate_is_conjunctive_and_failed_draw_is_retired(run, doc, pair, public):
    with open_queue(run, doc) as q:
        with pytest.raises(ValueError):
            q.note("PASS")
        batch = q.reserve(run / "model.pt")
        with pytest.raises(ValueError):
            q.finish(batch, suites=[True, 1], public=True, regression={}, report=run / "report.json")
        assert not q.finish(batch, suites=pair, public=public, regression={}, report=run / "report.json")
        assert q.status == "FAIL" and q.current_id == "D01.001" and q.passed == ()
    with open_queue(run) as q:
        assert q.consumed == 1 and q.parent is None
        with pytest.raises(RuntimeError, match="rejected"):
            q.reserve(run / "model.pt")
        with pytest.raises(RuntimeError, match="active"):
            q.finish(batch, suites=[True, True], public=True, regression={}, report=run / "report.json")


def test_interruption_and_copy_budget(doc, run):
    with open_queue(run, doc) as q:
        q.note("TRAIN", "cursor elsewhere")
    for number in range(1, 5):
        with pytest.raises(KeyboardInterrupt), open_queue(run) as q:
            assert q.current_id == "D01.001"
            assert q.status == ("TRAIN" if number == 1 else "INTERRUPTED")
            assert q.reserve(run / "model.pt") == number
            with pytest.raises(RuntimeError):
                q.reserve(run / "model.pt")
            raise KeyboardInterrupt
    with open_queue(run) as q:
        assert q.status == "INTERRUPTED" and q.consumed == 4
        with pytest.raises(RuntimeError, match="exhausted"):
            q.reserve(run / "model.pt")


def test_promotion_is_atomic_and_regression_restores_parent(doc, run, monkeypatch):
    checkpoint, report = run / "model.pt", run / "report.json"
    with open_queue(run, doc) as q:
        batch = q.reserve(checkpoint)
        with monkeypatch.context() as m:
            def fail_rename(*args):
                raise OSError("injected rename failure")
            m.setattr(os, "replace", fail_rename)
            with pytest.raises(OSError, match="rename"):
                q.finish(batch, suites=[True, True], public=True, regression={}, report=report)
        assert q.status == "BLIND" and q.passed == ()
        assert json.loads((run / "queue.json").read_text())["current_id"] == "D01.001"
        assert q.finish(batch, suites=[True, True], public=True, regression={}, report=report)
        assert q.current_id == "D01.002" and q.passed == ("D01.001",)
        assert q.parent == checkpoint and q.consumed == 0
    with open_queue(run) as q:
        candidate = run / "candidate.pt"
        candidate.write_bytes(b"tentative candidate")
        batch = q.reserve(candidate)
        with pytest.raises(ValueError, match="previous"):
            q.finish(batch, suites=[True, True], public=True, regression={}, report=report)
        assert not q.finish(batch, suites=[True, True], public=True,
                            regression={"D01.001": False}, report=report)
    with open_queue(run) as q:
        assert q.current_id == "D01.002" and q.passed == ("D01.001",)
        assert q.parent == checkpoint and q.consumed == 1 and q.status == "ROLLBACK"
    checkpoint.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="changed"), open_queue(run):
        pass


def test_frozen_weight_digest_and_relative_root(doc, run, monkeypatch):
    monkeypatch.chdir(run.parent)
    with open_queue(run.name, doc) as q:
        batch = q.reserve(f"{run.name}/model.pt")
        (run / "model.pt").write_bytes(b"changed")
        with pytest.raises(ValueError, match="changed"):
            q.finish(batch, suites=[True, True], public=True, regression={}, report=run / "report.json")
        assert q.passed == ()


def test_corrupt_and_missing_snapshot_are_not_reinitialized(doc, run):
    with open_queue(run, doc):
        pass
    path = run / "queue.json"
    state = json.loads(path.read_text())
    state.pop("sha256")
    state["current_id"] = "D01.003"
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="digest"), open_queue(run, doc):
        pass
    path.write_text(json.dumps(dict(state, sha256=digest(state))))
    with pytest.raises(ValueError, match="cursor"), open_queue(run, doc):
        pass
    path.unlink()
    with pytest.raises(ValueError, match="snapshot"), open_queue(run, doc):
        pass
