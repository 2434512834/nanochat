"""Offline, paired CPT corpus selection from two native checkpoints."""
from contextlib import closing
from decimal import Decimal
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from data.parquet.quality import sha256_file
from nanochat.checkpoint_manager import build_model, tokenizer_sha256
from nanochat.common import resolve_precision_policy
from nanochat.model_eligibility import require_eligible
from nanochat.training_routes.admission import SplitGuard, parse_training_row
from nanochat.training_routes.chunked_loss import projected_loss
from nanochat.training_routes.context_extension import CorpusWindows
from .release import new_directory


_METHOD = "document_mean_reference_nll_minus_teacher_nll"


def bind_selection(path, train, validation, counters, tokenizer_hash):
    """Pin the actual primary CPT input and selection ledger before any sampling or deduplication."""
    raw = path.read_bytes()
    report = parse_training_row(raw)
    if (type(report.get("version")) is not int or report["version"] != 1
            or report.get("method") != _METHOD):
        raise ValueError("Unknown CPT selection manifest")
    rows = sum(bucket["rows"] for bucket in counters.values())
    targets = sum(bucket["targets"] for bucket in counters.values())
    if (report.get("train_sha256") != train["sha256"]
            or type(report.get("selected_rows")) is not int or report["selected_rows"] != rows
            or type(report.get("selected_tokens")) is not int or report["selected_tokens"] != targets):
        raise ValueError("Selected CPT training file, document count or token count changed")
    held = report.get("validation")
    if (not isinstance(held, list)
            or not all(isinstance(item, dict) and isinstance(item.get("sha256"), str) for item in held)
            or (held and not any(validation["sha256"] == item["sha256"] for item in held))):
        raise ValueError("CPT validation file differs from selection")
    ids = {}
    for role in ("reference", "teacher"):
        model = report.get(role)
        if (not isinstance(model, dict) or model.get("tokenizer_sha256") != tokenizer_hash
                or not isinstance(model.get("checkpoint_id"), str)
                or not re.fullmatch("[0-9a-f]{32}", model["checkpoint_id"])):
            raise ValueError(f"Invalid {role} identity or tokenizer for selected CPT data")
        ids[role] = model["checkpoint_id"]
    if ids["reference"] == ids["teacher"]:
        raise ValueError("Reference and teacher must be distinct checkpoints")
    ledger = path.with_name("scores.jsonl")
    if ledger.is_symlink() or not ledger.is_file() or sha256_file(ledger) != report.get("scores_sha256"):
        raise ValueError("CPT score ledger is missing or changed")
    return dict(method=_METHOD, manifest_sha256=hashlib.sha256(raw).hexdigest(),
                scores_sha256=report["scores_sha256"], checkpoints=ids)


def _scan(path, visit, *, parse=True):
    """Use physical JSONL line numbers. Include empty lines in the file identity."""
    digest = hashlib.sha256()
    rows = 0
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                if parse:
                    visit(line, raw, parse_training_row(raw.decode("utf-8")))
                else:
                    visit(line, raw)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            rows += 1
    if not rows:
        raise ValueError(f"{path}: no documents")
    return dict(path=str(path), sha256=digest.hexdigest(), rows=rows)


@torch.inference_mode()
def _document_score(model, windows, chunk):
    """Sum over targets before normalizing. A partial final window is not a full document."""
    digest = hashlib.sha256()
    count = 0
    device = model.get_device()
    total = torch.zeros((), dtype=torch.float64, device=device)
    for ((ids, labels),) in windows:
        # CPT only masks a left overlap. Include it in the trunk but never score it twice.
        start = labels.count(-100)
        if start == len(labels) or any(y != -100 for y in labels[:start]):
            raise ValueError("Expected a nonempty CPT window with only left overlap masked")
        pair = np.asarray([ids, labels], dtype="<i8")
        digest.update(len(ids).to_bytes(8, "little"))
        digest.update(pair)
        data = torch.from_numpy(pair).to(device)
        states = model(data[:1], logits_mode="hidden")
        nll = projected_loss(model._project_logits, states[:, start:], data[1, start:],
                             chunk, "none", loss_fn=model._training_loss)
        total.add_(nll.sum(dtype=torch.float64))
        count += len(labels) - start
        del states, nll
    if not count:
        raise ValueError("Document has no supervised tokens")
    mean = total.item() / count
    if not math.isfinite(mean) or mean < 0:
        raise ValueError("Invalid per-token document loss")
    return digest.hexdigest(), count, mean


def _score_pass(db, source, guard, checkpoint, precision, limit, chunk, reference=None):
    directory, step = checkpoint
    if type(step) is not int or step < 0 or not (Path(directory) / f"meta_{step:06d}.json").is_file():
        raise ValueError("Expected an explicit, local nanochat checkpoint directory and step")
    model, tokenizer, meta = build_model(
        directory, step, precision.device, "eval", attention_backend="sdpa", precision_policy=precision)
    require_eligible(meta)
    if meta.get("checkpoint_kind") == "diagnostic" or model.training:
        raise ValueError("Corpus selection needs a non-diagnostic evaluation checkpoint")
    model.context_policy.check_sequence_len(limit, model=model, purpose="CPT scoring window")
    fingerprint = tokenizer_sha256(tokenizer)
    if reference is not None:
        if reference["checkpoint_id"] == meta["checkpoint_id"]:
            raise ValueError("Reference and teacher must be distinct checkpoints")
        if reference["tokenizer_sha256"] != fingerprint or reference["vocab_size"] != model.config.vocab_size:
            raise ValueError("Reference and teacher must use the same tokenizer and vocabulary")
    # Reuse the training encoder, including BOS, previous-token carry and per-row window overrides.
    options = SimpleNamespace(fim_rate=0., task=(), replay=None, replay_validation=None, corpus_context=())
    windows = CorpusWindows(options, limit)

    def visit(line, raw, row):
        if row.get("split", "train") != "train":
            raise ValueError("Only training rows may be selected")
        if reference is None:
            guard.check(row, False)
        encoded = windows.encode(row, "train", tokenizer, None, False)
        token_hash, count, nll = _document_score(model, encoded, chunk)
        key = (line, hashlib.sha256(raw).hexdigest(), token_hash, count)
        if reference is None:
            db.execute("INSERT INTO scores VALUES (?, ?, ?, ?, ?, NULL)", (*key, nll))
        else:
            changed = db.execute(
                "UPDATE scores SET teacher_nll=? WHERE line=? AND row_sha256=? "
                "AND windows_sha256=? AND tokens=? AND teacher_nll IS NULL", (nll, *key))
            if changed.rowcount != 1:
                raise ValueError("Document bytes, token windows or denominator changed between scoring passes")

    identity = _scan(source, visit)
    files = meta["checkpoint_manifest"]["files"]
    model_hash = next(item["sha256"] for item in files if item["path"] == f"model_{step:06d}.pt")
    return identity, dict(directory=str(Path(directory).resolve()), step=step,
                          checkpoint_id=meta["checkpoint_id"], model_sha256=model_hash,
                          model_config_sha256=meta["model_config_sha256"],
                          tokenizer_sha256=fingerprint, vocab_size=model.config.vocab_size)


def _export(db, root, source, identity, keep):
    # Ties use physical line order. Emit the winning rows in source order, without rewriting metadata.
    db.execute("CREATE TABLE chosen (line INTEGER PRIMARY KEY)")
    db.execute("INSERT INTO chosen SELECT line FROM scores ORDER BY reference_nll - teacher_nll DESC, line LIMIT ?",
               (keep,))
    rows = db.execute("SELECT scores.*, reference_nll - teacher_nll AS difference, "
                      "chosen.line IS NOT NULL AS selected FROM scores LEFT JOIN chosen USING(line) "
                      "ORDER BY scores.line")
    selected = tokens = kept_tokens = 0
    train, audit = root / "train.jsonl", root / "scores.jsonl"
    with train.open("xb") as out, audit.open("x", encoding="utf-8", newline="\n") as report:
        def write(line, raw):
            nonlocal selected, tokens, kept_tokens
            entry = next(rows, None)
            if (entry is None or entry["line"] != line
                    or entry["row_sha256"] != hashlib.sha256(raw).hexdigest()):
                raise ValueError("Source changed before export")
            record = dict(entry)
            record["selected"] = bool(record["selected"])
            tokens += record["tokens"]
            if record["selected"]:
                selected += 1
                kept_tokens += record["tokens"]
                out.write(raw)
            report.write(json.dumps(record, allow_nan=False) + "\n")

        # Both passes parsed these rows. Only copy bytes that still match the scored fingerprints.
        if _scan(source, write, parse=False) != identity or next(rows, None) is not None or selected != keep:
            raise ValueError("Source or selection count changed before export")
    return dict(selected_rows=selected, total_tokens=tokens, selected_tokens=kept_tokens,
                train_sha256=sha256_file(train), scores_sha256=sha256_file(audit))


def select_cpt_data(*, train, reference, teacher, output_dir, max_seq_len, keep_ratio,
                    validation=(), projection_chunk=128, device="cpu", compute_dtype="auto"):
    """Write a new train.jsonl, score ledger and manifest. Never edit training inputs."""
    if type(keep_ratio) not in (int, float) or not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio must be in (0, 1]")
    if any(type(n) is not int or n < 1 for n in (max_seq_len, projection_chunk)):
        raise ValueError("Context and projection sizes must be positive integers")
    source = Path(train).resolve(strict=True)
    precision = resolve_precision_policy(device, compute_dtype)
    guard = SplitGuard("cpt", include_documents=True)

    def register(line, raw, row):
        if row.get("split", "validation") not in ("dev", "val", "validation"):
            raise ValueError("Expected a CPT validation document")
        guard.check(row, True)

    with new_directory(output_dir) as root:
        held = [_scan(Path(path).resolve(strict=True), register) for path in validation]
        with TemporaryDirectory(dir=root) as tmp, closing(sqlite3.connect(Path(tmp) / "scores.db")) as db:
            db.row_factory = sqlite3.Row
            db.execute("CREATE TABLE scores (line INTEGER PRIMARY KEY, row_sha256 TEXT NOT NULL, "
                       "windows_sha256 TEXT NOT NULL, tokens INTEGER NOT NULL, "
                       "reference_nll REAL NOT NULL, teacher_nll REAL)")
            identity, ref = _score_pass(db, source, guard, reference, precision, max_seq_len, projection_chunk)
            keep = int(Decimal(str(keep_ratio)) * identity["rows"])
            if not keep:
                raise ValueError("keep_ratio would select zero documents")
            # Drop cycles from the first model before allocating the second model.
            gc.collect()
            second, teach = _score_pass(db, source, guard, teacher, precision, max_seq_len, projection_chunk, ref)
            if second != identity:
                raise ValueError("Source changed between scoring passes")
            summary = _export(db, root, source, identity, keep)
        if any(sha256_file(item["path"]) != item["sha256"] for item in held):
            raise ValueError("Validation input changed during selection")
        manifest = dict(version=1, method=_METHOD,
                        tie_break="source_line_ascending", source=identity, validation=held,
                        reference=ref, teacher=teach, precision=precision.as_dict(), torch_version=str(torch.__version__),
                        attention_backend="sdpa", max_seq_len=max_seq_len, projection_chunk=projection_chunk,
                        keep_ratio=keep_ratio, **summary)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
                                             + "\n", encoding="utf-8")
    return manifest
