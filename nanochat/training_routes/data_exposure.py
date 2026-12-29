"""Role-aware source evidence recovered from exact checkpoint ancestry."""

import hashlib
from pathlib import Path
import unicodedata

from data.document_identity import DOCUMENT_COLUMNS, document_ids
from nanochat.dataset_isolation import checked_sha256, shard_stat

from .admission import SplitGuard, parse_training_row, required_text


PROTOCOL = "role-bound-exposure-v1"
TRAIN_ROLES = frozenset({"PRETRAIN_TRAIN", "STAGE_TRAIN", "REPLAY_TRAIN", "TEACHER_TRAIN",
                         "DISTILLATION_TRAIN", "REWARD_TRAIN"})
TEST_ROLES = frozenset({"PUBLIC_TEST", "SEALED_FINAL_TEST", "OOD_TEST"})
HELD_ROLES = TEST_ROLES | {"STAGE_VALIDATION", "MODEL_SELECTION_DEV", "CALIBRATION", "INDEPENDENT_BENCHMARK"}


def require_test_independence(selection, test):
    if overlap := selection & test:
        kinds = ", ".join(sorted({kind for kind, _ in overlap}))
        raise ValueError(f"Reserved Test overlaps validation or model-selection development identities ({kinds})")


def source_record(path, digest, role, mode, *, representation="jsonl"):
    if role not in TRAIN_ROLES | HELD_ROLES or mode not in {"cpt", "distill", "dpo", "rlvr"}:
        raise ValueError("Invalid data exposure source role or mode")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("A data exposure source needs a verified SHA256")
    if representation not in {"jsonl", "base_parquet", "dialogue_parquet"}:
        raise ValueError("Unknown exposure source representation")
    return {"path": str(Path(path).resolve()), "sha256": digest, "data_role": role, "mode": mode,
            "representation": representation, "used_for_update": role in TRAIN_ROLES}


def native_record(label, path, digest, mode, *, reward=False):
    if label in {"validation", "replay_validation"}:
        role = "STAGE_VALIDATION"
    elif reward:
        role = "REWARD_TRAIN"
    elif label == "replay":
        role = "REPLAY_TRAIN"
    elif mode == "distill":
        role = "DISTILLATION_TRAIN"
    else:
        role = "STAGE_TRAIN"
    return source_record(path, digest, role, mode)


def base_records(identity):
    records = []
    for row in identity.get("shards", ()):
        role = {"train": "PRETRAIN_TRAIN", "val": "STAGE_VALIDATION", "test": "PUBLIC_TEST"}[row["split"]]
        representation = "base_parquet" if Path(row["path"]).suffix == ".parquet" else "jsonl"
        if representation == "jsonl" and role == "PRETRAIN_TRAIN":
            role = "REPLAY_TRAIN"
        records.append(source_record(row["path"], row["sha256"], role, "cpt", representation=representation))
    return records


def checkpoint_history(metadata):
    """Trust only the selected checkpoint and the explicitly bound parent IDs."""
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint

    sources, unknown, visited = [], [], set()
    while metadata is not None:
        checkpoint_id = metadata.get("checkpoint_id")
        if not checkpoint_id or checkpoint_id in visited:
            raise ValueError("Missing or repeated checkpoint in data exposure ancestry")
        visited.add(checkpoint_id)
        identity = metadata.get("training_data_identity")
        local = metadata.get("local_data_exposure")
        stage = metadata.get("stage_training") or {}
        if local is not None:
            if local.get("protocol") != PROTOCOL or not isinstance(local.get("sources"), list):
                raise ValueError("Unsupported local checkpoint data exposure protocol")
            for item in local["sources"]:
                canonical = source_record(item["path"], item["sha256"], item["data_role"], item["mode"],
                                          representation=item["representation"])
                if any(canonical[key] != item.get(key) for key in canonical):
                    raise ValueError("Malformed checkpoint data exposure source")
                sources.append(item)
            if local.get("complete") is not True:
                unknown.append(checkpoint_id)
        elif identity is not None:
            sources.extend(base_records(identity))
            if not (identity.get("isolation", {}).get("complete")
                    and {"PRETRAIN_TRAIN", "STAGE_VALIDATION", "PUBLIC_TEST"}
                    <= {item["data_role"] for item in sources}):
                unknown.append(checkpoint_id)
        elif stage.get("inputs"):
            settings = stage.get("settings", {})
            mode = stage.get("objective")
            mode = mode if mode in {"cpt", "rlvr"} else "distill" if mode in {"logits_kd", "response_ce"} else "dpo"
            sources.extend(native_record(label, row["path"], row["sha256"], mode)
                           for label, row in stage["inputs"].items() if label != "schedule")
            if settings.get("online_reward") or settings.get("continual_config") or stage.get("reference"):
                unknown.append(checkpoint_id)
        else:
            unknown.append(checkpoint_id)
        parent = stage.get("source") or metadata.get("sft_parent")
        if not parent:
            break
        directory = parent.get("checkpoint_dir")
        if not directory or not parent.get("checkpoint_id") or type(parent.get("step")) is not int:
            if checkpoint_id not in unknown:
                unknown.append(checkpoint_id)
            break
        metadata = _verify_candidate_checkpoint(Path(directory), parent["step"], purpose="model")
        if metadata.get("checkpoint_id") != parent["checkpoint_id"]:
            raise ValueError("Data exposure parent checkpoint identity changed")
    return {"protocol": PROTOCOL, "sources": sources, "unverified_checkpoints": unknown}


def _base_rows(path):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        columns = [key for key in ("text", "turns", *DOCUMENT_COLUMNS) if key in names]
        if not columns or columns[0] != "text" or any(names.count(key) != 1 for key in columns):
            raise ValueError(f"Expected unambiguous BASE document columns: {path}")
        for batch in parquet.iter_batches(columns=columns, batch_size=4096, use_threads=False):
            if columns == ["text"]:
                for text in batch.column(0).to_pylist():
                    yield text, (), ()
            else:
                for row in batch.to_pylist():
                    turns = row.get("turns") or ()
                    if not isinstance(turns, (list, tuple)):
                        raise ValueError(f"Invalid retained BASE turns: {path}")
                    yield row["text"], tuple(document_ids(row)), turns[::2]


def _rows(source):
    path = Path(source["path"])
    representation = source["representation"]
    if representation == "dialogue_parquet":
        # The constructor scans all shards in a directory, so use the exact file instead.
        import pyarrow.parquet as pq
        from data.session_identity import SESSION_FIELDS
        from tasks.lccc import classify_lccc_turns

        with pq.ParquetFile(path) as parquet:
            fields = ("turns", *DOCUMENT_COLUMNS, *SESSION_FIELDS, "group_id", "parent_id", "sample_id",
                      "semantic_cluster", "family_id", "source_id")
            columns = [name for name in fields if name in parquet.schema_arrow.names]
            for batch in parquet.iter_batches(columns=columns, batch_size=2048):
                for row in batch.to_pylist():
                    decision = classify_lccc_turns(row.pop("turns"))
                    if decision["status"] == "accepted":
                        yield {**row, "messages": decision["messages"]}
    else:
        with path.open("rb") as stream:
            for line in stream:
                if line.strip():
                    yield parse_training_row(line)


def _check_base_training(path, held_out, *, train):
    """Compare actual BASE documents and retained dialogue prompts in one scan."""
    if not train:
        from data.session_identity import compact_hash
        from .admission import prompt_key

        for text, lineage, turns in _base_rows(path):
            held_out.update(("document", value) for value in lineage)
            held_out.add(("compact", compact_hash(text)))
            for prompt in (text, *turns):
                held_out.add(("prompt", prompt_key(prompt)))
                held_out.add(("compact_prompt", compact_hash(prompt)))
        return

    documents, prompts, compact = set(), set(), set()
    for kind, value in held_out:
        if kind == "document":
            documents.add(value)
        elif kind == "prompt":
            prompts.add(value)
        elif kind in {"compact", "compact_prompt"}:
            compact.add(bytes.fromhex(value))
    for line, (text, lineage, turns) in enumerate(_base_rows(path), 1):
        if not documents.isdisjoint(lineage):
            raise ValueError(f"Historical PRETRAIN_TRAIN {path}:{line}: Validation leakage (document)")
        for value in (text, *turns):
            normalized = unicodedata.normalize("NFKC", required_text(value, "document or turn"))
            words = normalized.split()
            if (prompts and hashlib.sha256(" ".join(words).encode()).digest() in prompts
                    or compact and hashlib.sha256("".join(words).casefold().encode()).digest() in compact):
                raise ValueError(f"Historical PRETRAIN_TRAIN {path}:{line}: Validation leakage (prompt or compact)")


def check_sources(sources, held_out, *, train):
    """Register historical held-out keys or compare historical training to held-out keys."""
    visited = set()
    for item in sources:
        role = item["data_role"]
        if (role in TRAIN_ROLES) != train:
            continue
        key = tuple(item[name] for name in ("path", "sha256", "mode", "data_role"))
        if key in visited:
            continue
        visited.add(key)
        path = item["path"]
        before = checked_sha256(path)
        if before[0] != item["sha256"]:
            raise ValueError(f"Historical {role} data SHA256 changed: {path}")
        if item["representation"] == "base_parquet":
            _check_base_training(path, held_out, train=train)
        else:
            guard = SplitGuard(item["mode"], held_out=held_out, include_documents=True,
                               reward=role == "REWARD_TRAIN", session_isolation=True)
            for line, row in enumerate(_rows(item), 1):
                try:
                    if item["mode"] == "cpt" and "text" not in row and item["representation"] == "jsonl":
                        from .continual import register

                        register(held_out, row, not train, session_isolation=True)
                    else:
                        guard.check(row, not train, test=role in TEST_ROLES)
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"Historical {role} {path}:{line}: {error}") from error
        if shard_stat(path) != before[1]:
            raise ValueError(f"Historical {role} changed while auditing: {path}")
