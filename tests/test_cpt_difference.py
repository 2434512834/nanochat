"""Differential document selection, raw row identity and the optional CPT handoff."""
from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from data.parquet.quality import sha256_file
from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint, tokenizer_sha256
from nanochat.corpus import difference
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.stage_options import stage_settings
from scripts import select_cpt_data, stage_train
from test_checkpoint_manager import make_tokenizer, small_config


def _model(tokenizer, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GPT(replace(small_config(tokenizer), compute_dtype="float32"))
        model.init_weights()
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    return model.eval()


def _setup(root, *, tie=False, other_tokenizer=False):
    tokenizer = make_tokenizer()
    models = []
    for step in (0, 1):
        tok = make_tokenizer("rank") if step and other_tokenizer else tokenizer
        model = _model(tok, 42 if tie else 42 + step)
        models.append(model)
        save_checkpoint(root / "models", step, model.state_dict(), None, bind_model_config(model.config),
                        tokenizer=tok)
    rows = [
        dict(text="short", document_id=0, split="train"),
        dict(text="前缀 abc 中段 xyz 尾", context_tokens=5, overlap_tokens=2, document_id="b"),
        dict(text="unseen", domain="news", source_document=["x", "y"]),
        dict(text="f", order_id="order-5"),
    ]
    raw = [json.dumps(row, ensure_ascii=False).encode("utf8") for row in rows]
    train, held = root / "input.jsonl", root / "held.jsonl"
    train.write_bytes(raw[0] + b"\r\n\n" + raw[1] + b"\n" + raw[2] + b"\n" + raw[3])
    held.write_text(json.dumps(dict(text="held-out", document_id="reserved")), encoding="utf8")
    opts = dict(train=train, validation=[held], reference=(root / "models", 0),
                teacher=(root / "models", 1), output_dir=root / "chosen",
                max_seq_len=8, projection_chunk=2, keep_ratio=.5)
    return opts, tokenizer, models, rows


@torch.no_grad()
def _dense_nll(model, tokenizer, row):
    losses = []
    for ((ids, labels),) in encode_row(row, "cpt", tokenizer, row.get("context_tokens", 8),
                                      stride_overlap=row.get("overlap_tokens", 0)):
        y = torch.tensor(labels)
        logits = model(torch.tensor([ids]))[0].float()
        losses.extend(F.cross_entropy(logits[y != -100], y[y != -100], reduction="none").tolist())
    assert len(losses) == len(tokenizer.encode(row["text"]))
    return sum(losses) / len(losses)


def test_scores_match_full_vocab_and_all_unmasked_targets(tmp_path):
    opts, tok, models, rows = _setup(tmp_path)
    report = difference.select_cpt_data(**opts)
    root = opts["output_dir"]
    ledger = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
    assert [item["line"] for item in ledger] == [1, 3, 4, 5]
    assert report["source"]["sha256"] == sha256_file(opts["train"])
    assert report["scores_sha256"] == sha256_file(root / "scores.jsonl")
    assert report["train_sha256"] == sha256_file(root / "train.jsonl")
    assert report["selected_rows"] == 2 and report["source"]["rows"] == 4
    for item, row in zip(ledger, rows, strict=True):
        ref, teacher = [_dense_nll(model, tok, row) for model in models]
        assert item["tokens"] == len(tok.encode(row["text"]))
        assert item["reference_nll"] == pytest.approx(ref, abs=2e-6)
        assert item["teacher_nll"] == pytest.approx(teacher, abs=2e-6)
        assert item["difference"] == pytest.approx(ref - teacher, abs=4e-6)
    best = sorted(ledger, key=lambda item: (-item["difference"], item["line"]))[:2]
    selected = [item for item in ledger if item["selected"]]
    assert selected == sorted(best, key=lambda item: item["line"])
    raw = opts["train"].read_bytes().splitlines(keepends=True)
    assert (root / "train.jsonl").read_bytes() == b"".join(raw[item["line"] - 1] for item in selected)
    assert report["selected_tokens"] == sum(item["tokens"] for item in selected)
    with pytest.raises(FileExistsError):
        difference.select_cpt_data(**opts)


def test_cli_ties_and_stage_binding(tmp_path, monkeypatch):
    opts, tok, _, _ = _setup(tmp_path, tie=True)
    root = opts["output_dir"]
    args = ["--train", str(opts["train"]), "--validation", str(opts["validation"][0]),
            "--output-dir", str(root), "--keep-ratio=.5", "--max-seq-len=8", "--device=cpu"]
    for role in ("reference", "teacher"):
        directory, step = opts[role]
        args.extend([f"--{role}-dir", str(directory), f"--{role}-step", str(step)])
    select_cpt_data.main(args)
    raw = opts["train"].read_bytes().splitlines(keepends=True)
    assert (root / "train.jsonl").read_bytes() == raw[0] + raw[2]
    assert stage_settings(SimpleNamespace(selection_manifest=None)) == {}
    out = tmp_path / "output"
    manifest = root / "manifest.json"
    monkeypatch.setattr(sys, "argv", ["cpt", "--train", str(root / "train.jsonl"),
        "--selection-manifest", str(manifest), "--validation", str(opts["validation"][0]),
        "--source-dir", str(opts["reference"][0]), "--source-step=0", "--steps=1",
        "--device=cpu", "--output-dir", str(out)])
    stage_train.main("cpt")
    _, _, meta = load_checkpoint(out, 1, "cpu")
    training = meta["stage_resume"]["contract"]["training"]
    assert training["inputs"]["train"]["selection"]["manifest_sha256"] == sha256_file(manifest)
    assert training["settings"]["selection_manifest"] == str(manifest.resolve())
    assert json.loads(manifest.read_text())["teacher"]["tokenizer_sha256"] == tokenizer_sha256(tok)


@pytest.mark.parametrize("problem,pattern", [
    ("same", "distinct"), ("tokenizer", "tokenizer"), ("changed", "changed"),
    ("split", "training rows"), ("leak", "Validation leakage"), ("empty", "zero documents"),
    ("nonfinite", "Invalid per-token"), ("limit", "context limit"),
])
def test_failures_never_publish_a_partial_selection(tmp_path, monkeypatch, problem, pattern):
    opts, _, _, _ = _setup(tmp_path, other_tokenizer=problem == "tokenizer")
    if problem == "same":
        opts["teacher"] = opts["reference"]
    elif problem == "changed":
        load = difference.build_model

        def drift(directory, step, *args, **kwargs):
            if step == 1:
                opts["train"].write_bytes(opts["train"].read_bytes().replace(b"short", b"other"))
            return load(directory, step, *args, **kwargs)

        monkeypatch.setattr(difference, "build_model", drift)
    elif problem == "split":
        opts["train"].write_text(json.dumps(dict(text="x", split="test")))
    elif problem == "leak":
        opts["train"].write_text(json.dumps(dict(text="different", source_document_id="reserved")))
    elif problem == "empty":
        opts["keep_ratio"] = .01
    elif problem == "nonfinite":
        monkeypatch.setattr(GPT, "_training_loss", lambda self, x, y, reduction: torch.full(y.shape, torch.nan))
    elif problem == "limit":
        opts["max_seq_len"] = 9
    with pytest.raises(ValueError, match=pattern):
        difference.select_cpt_data(**opts)
    assert not opts["output_dir"].exists()


def test_manifest_rejects_replaced_inputs_and_ledger(tmp_path):
    opts, tok, _, _ = _setup(tmp_path)
    report = difference.select_cpt_data(**opts)
    root = opts["output_dir"]
    train = {"sha256": report["train_sha256"]}
    val = report["validation"][0]
    counts = {"window": dict(rows=report["selected_rows"], targets=report["selected_tokens"])}
    inputs = [root / "manifest.json", train, val, counts, tokenizer_sha256(tok)]
    for i, replacement in [(1, {"sha256": "wrong"}), (2, {"sha256": "wrong"}),
                           (3, {"window": dict(rows=2, targets=0)}), (4, "wrong")]:
        changed = inputs.copy()
        changed[i] = replacement
        with pytest.raises(ValueError):
            difference.bind_selection(*changed)
    (root / "scores.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="ledger"):
        difference.bind_selection(*inputs)


def test_identical_row_bytes_cannot_hide_a_changed_token_window(tmp_path, monkeypatch):
    opts, _, _, _ = _setup(tmp_path)
    encode = difference.CorpusWindows.encode
    seen = set()

    def changed(self, row, *args, **kwargs):
        for ((ids, labels),) in encode(self, row, *args, **kwargs):
            if row.get("document_id") == 0:
                # Keep the labels and denominator identical but change the causal input.
                if seen:
                    ids = [1, *ids[1:]]
                seen.add("first")
            yield ((ids, labels),)

    monkeypatch.setattr(difference.CorpusWindows, "encode", changed)
    with pytest.raises(ValueError, match="token windows"):
        difference.select_cpt_data(**opts)
    assert not opts["output_dir"].exists()
