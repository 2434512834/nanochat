"""Checks on archived answers use raw generated IDs and include adversarial negatives."""

from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest
import torch

from research.advanced_llm import prompt_copy as pc


class ByteFixture:
    """Minimal reversible stub for testing masks and exact-fit boundaries only."""

    @staticmethod
    def get_bos_token_id():
        return 256

    @staticmethod
    def encode(text):
        return list(text.encode())

    @staticmethod
    def decode(ids):
        return bytes(ids).decode()

    @staticmethod
    def render_next_turn(text):
        return [256, 257, *text.encode(), 258, 259]

    @staticmethod
    def encode_special(token):
        assert token == "<|assistant_end|>"
        return 260


@pytest.mark.parametrize("arm,end,overhead", [("native", 10, 1), ("chat", 260, 4)])
def test_shift_mask_padding_and_exact_boundary(arm, end, overhead):
    tok = ByteFixture()
    span = pc.WIDTH - 4 - overhead
    rows = [("x" * span, "0007")] + [("a", "0056")] * (pc.BATCH - 1)
    x, y = pc.batches(tok, rows, arm)
    for i, (text, value) in enumerate(rows):
        n = len(text) + overhead
        digits = torch.tensor(list(value.encode()))
        assert torch.equal(x[0, i, n : n + 4], digits)
        assert torch.equal(y[0, i, n - 1 : n + 3], digits)
        assert y[0, i, n + 3].item() == end
        assert y[0, i, : n - 1].eq(-1).all() and y[0, i, n + 4 :].eq(-1).all()
    for wrong in [[("x" * (span + 1), "0007")] * pc.BATCH, rows[:-1], [], [("x", "１２３４")] * pc.BATCH]:
        with pytest.raises(ValueError):
            pc.batches(tok, wrong, arm)
    capture = pc.Capture(tok, end)
    assert capture.encode_special("<|assistant_end|>") == end
    assert capture.decode([48, 49]) == "01" and capture.raw == [48, 49]


def test_frozen_source_and_pair_design():
    rows = pc.training_rows()
    assert len(set(a for _, a in rows)) == len(rows) == pc.STEPS * pc.BATCH
    questions = list(pc.questions())
    assert len({q for _, q in questions}) == len(questions) == 152
    train_answers = set(a for _, a in rows)
    assert not train_answers.intersection(m["expected"] for m, _ in questions)
    assert not {q for _, q in rows}.intersection(t for _, t in questions)
    assert all(set(q).isdisjoint(pc.UNSEEN) for q, _ in rows)
    for (a, s), (b, t) in zip(questions[::2], questions[1::2], strict=True):
        assert a["expected"] != b["expected"]
        assert a["group"] == b["group"] and a["pair"] == b["pair"]
        assert a["expected"] in s and b["expected"] in t
        if a["flip"] == "query":
            assert s.rsplit("\n", 1)[0] == t.rsplit("\n", 1)[0]
        elif a["group"] != "copy":
            assert s.rsplit("\n", 1)[1] == t.rsplit("\n", 1)[1]


def archive():
    path = pc.HERE.parent / "benchmarks" / "A1_prompt_copy.json"
    assert (
        pc.digest(path.read_bytes()) == "57c3ad148a981af55c801090c7f70d5484bc57f390f9912be71ce7805f9ca2f6"
    )
    return json.loads(path.read_bytes())


def test_real_archive_and_no_text_substitution():
    d = archive()
    pc.verify(d)
    rows = d["arms"]["chat"]["after"]["rows"]
    for row in rows:
        row.update(ids=list(row["expected"].encode()), stop="end", output_tokens=4)
    scores = pc.score(rows, "chat")
    for s in scores.values():
        assert s["strict"] == 2 * s["both"] == s["n"]
    # Text claims the right answer, while generated IDs are wrong or continue after four tokens.
    for row in rows[:2]:
        row["prediction"] = row["expected"]
    rows[0]["ids"].append(48)
    rows[0]["output_tokens"] = 5
    rows[1]["ids"] = [111] * 4
    scores = pc.score(rows, "chat")["copy"]
    assert (scores["first_four"], scores["strict"], scores["both"]) == (31, 30, 15)


def test_archived_optimizer_metadata_roundtrips_without_enabling_training(tmp_path):
    from advanced_llm.config import validate
    from advanced_llm.experiment import make_optimizer, run, step

    recipe = archive()["recipe"]
    decoded = validate(recipe)
    assert json.loads(json.dumps(asdict(decoded))) == recipe
    assert json.loads(json.dumps(asdict(validate(decoded)))) == recipe
    with pytest.raises(ValueError, match="read-only"):
        make_optimizer(SimpleNamespace(recipe=decoded))
    with pytest.raises(ValueError, match="read-only"):
        step(SimpleNamespace(recipe=decoded), None, None, 0)
    output = tmp_path / "experiment"
    with pytest.raises(ValueError, match="read-only"):
        run(decoded, tmp_path, output, torch.device("cpu"))
    assert not output.exists()
    recipe["training"]["optimizer"] = "muon"
    with pytest.raises(ValueError, match="archived optimizer settings"):
        validate(recipe)


@pytest.mark.parametrize("entrypoint", ["experiment", "search"])
def test_training_cli_rejects_archive_before_loading_data(entrypoint, tmp_path, monkeypatch):
    import sys

    from advanced_llm import experiment, search

    module = experiment if entrypoint == "experiment" else search
    recipe = tmp_path / "archive.json"
    recipe.write_text(json.dumps(archive()["recipe"]), encoding="utf8")
    output = tmp_path / "training"
    argv = [entrypoint, str(recipe), "--dataset", str(tmp_path / "missing-input"),
            "--out", str(output), "--device", "cpu"]
    if entrypoint == "search":
        argv.extend(("--kv-heads", "2", "--gdn-every", "0", "--rotary", "1"))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(module, "prepare", lambda *args: pytest.fail("Archived data was loaded"))
    with pytest.raises(ValueError, match="read-only"):
        module.main()
    assert not output.exists()


@pytest.mark.parametrize(
    "key", ["mask", "silent", "source", "stop", "prompt", "terminator", "missing", "loss"]
)
def test_reject_invalid_archive(key):
    d = archive()
    arm = d["arms"]["native"]
    row = arm["after"]["rows"][0]
    if key == "mask":
        arm["history"][1]["labels"] -= 1
    elif key == "silent":
        arm["history"][0]["changed_tensors"] = 0
    elif key == "source":
        arm["identity"]["data"] = "0" * 64
    elif key == "stop":
        row["stop"] = "invalid"
    elif key == "prompt":
        row["prompt_sha256"] = "0" * 64
    elif key == "terminator":
        row["terminal"] = 260
    elif key == "missing":
        arm["after"]["rows"].pop()
    else:
        arm["history"][0]["objective"] = float("inf")
    with pytest.raises(ValueError):
        pc.verify(d)
