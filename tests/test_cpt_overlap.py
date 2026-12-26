"""CPT overlap must still find every full window before context chunking."""
from array import array
from itertools import product
import json
import sys

import pytest

from nanochat.training_routes import overlap


def _indexed(monkeypatch, width):
    monkeypatch.setattr(overlap, "_INDEX_THRESHOLD", 1)
    monkeypatch.setattr(overlap, "_INDEX_BYTES", 128)
    return overlap.ValidationOverlap(width)


@pytest.mark.parametrize("width", [8, 9, 16, 17, 64, 65])
def test_every_alignment_and_partial_final_group(monkeypatch, width):
    guard = _indexed(monkeypatch, width)
    document = list(range(70000, 70000 + width))
    guard.check(document, True)
    assert guard._bits is not None
    for offset in range(width + 2):
        for tail in ([], [1] * width):
            with pytest.raises(ValueError, match="Validation leakage"):
                guard.check([3] * offset + document + tail, False)
    guard.check([4] * width + document[1:], False)
    guard.check(document[:-1], False)


def test_binary_sequences_match_full_window_oracle(monkeypatch):
    guard = _indexed(monkeypatch, 8)
    documents = [[0] * 8, [1, 0, 1, 0, 1, 1, 1, 0, 1, 0], [1] * 10]
    for doc in documents:
        guard.check(doc, True)
    expected = {tuple(doc[i:i + 8]) for doc in documents for i in range(len(doc) - 7)}
    for sequence in product((0, 1), repeat=12):
        if any(sequence[i:i + 8] in expected for i in range(5)):
            with pytest.raises(ValueError, match="shared span"):
                guard.check(sequence, False)
        else:
            guard.check(sequence, False)


def test_prefilter_does_not_decide_on_collisions_or_join_documents(monkeypatch):
    guard = _indexed(monkeypatch, 8)
    monkeypatch.setattr(overlap, "crc32", lambda view: 0)
    first, second = list(range(10)), list(range(10, 20))
    guard.check(first, True)
    guard.check(second, True)
    guard.check([42] * 8 + first[-4:] + second[:4], False)
    with pytest.raises(ValueError, match="shared span"):
        guard.check([42] * 8 + second[-8:], False)
    # With every short fingerprint colliding, the candidates must be
    # exactly the original full-window fingerprints, without duplicated starts.
    tokens = list(range(37))
    view = memoryview(array("I", tokens))
    assert list(guard._candidates(view)) == list(guard.fingerprints(tokens))


def test_small_corpora_and_training_triggered_activation(monkeypatch):
    monkeypatch.setattr(overlap, "_INDEX_THRESHOLD", 32)
    guard = overlap.ValidationOverlap(8)
    doc = list(range(8))
    guard.check(doc, True)
    guard.check([42] * 10, False)
    assert guard._bits is None
    doc[:] = [0] * 8
    with pytest.raises(ValueError, match="shared span"):
        guard.check([42] * 33 + list(range(8)), False)
    assert guard._bits is not None and not guard._pending
    guard.check([76] * 8, True)
    with pytest.raises(ValueError, match="shared span"):
        guard.check([76] * 48, False)
    short = overlap.ValidationOverlap(3)
    short.check([31] * 50, True)
    assert short._bits is None and not short._pending
    with pytest.raises(ValueError, match="shared span"):
        short.check([32] * 40 + [31] * 3, False)


def test_validation_triggered_activation_includes_buffered_documents(monkeypatch):
    monkeypatch.setattr(overlap, "_INDEX_THRESHOLD", 24)
    guard = overlap.ValidationOverlap(8)
    guard.check([1] * 7, True)
    assert not guard.held_out
    guard.check([2] * 9, True)
    guard.check([3] * 7 + [2] * 5, False)
    assert guard._bits is None
    guard.check([4] * 15, True)
    assert guard._bits is not None and not guard._pending
    for value in (2, 4):
        with pytest.raises(ValueError, match="shared span"):
            guard.check([0] * 15 + [value] * 8, False)


def test_irrelevant_groups_skip_full_hashes(monkeypatch):
    guard = _indexed(monkeypatch, 64)
    monkeypatch.setattr(overlap, "crc32", lambda view: view[0])
    guard.check([1] * 80, True)
    calls = []
    full = overlap.blake2b

    def counted(view, *, digest_size):
        calls.append(len(view))
        return full(view, digest_size=digest_size)

    monkeypatch.setattr(overlap, "blake2b", counted)
    guard.check([2] * 2048, False)
    assert not calls
    with pytest.raises(ValueError, match="shared span"):
        guard.check([2] * 2048 + [1] * 64, False)
    assert calls and set(calls) == {64}


def test_replay_validation_catches_span_across_context_chunks(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    from scripts import stage_train
    from test_checkpoint_manager import make_tokenizer, small_config

    monkeypatch.setattr(overlap, "_INDEX_THRESHOLD", 1)
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    source, output = tmp_path / "source", tmp_path / "output"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    argv = ["cpt", "--source-dir", str(source), "--source-step=0", "--output-dir", str(output),
            "--device=cpu", "--steps=1", "--reject-overlap-tokens=9", "--example-storage=disk"]
    for split, content in (("validation", "m" * 12), ("replay-validation", "xyzbcdefghij"),
                           ("train", "n" * 12), ("replay", "q" * 7 + "bcdefghij")):
        path = tmp_path / (split + ".jsonl")
        path.write_text(json.dumps({"text": content}) + "\n", encoding="utf8")
        argv.extend(["--" + split, str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match=r"replay\.jsonl:1: Validation leakage: shared span of 9 tokens"):
        stage_train.main("cpt")
    assert not list(output.glob("meta_*.json"))
