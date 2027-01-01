"""Role-aware source evidence recovered from exact checkpoint ancestry."""

import hashlib
import json
from pathlib import Path
import unicodedata

from data.document_identity import LINEAGE_COLUMNS, lineage_keys
from nanochat.dataset_isolation import checked_sha256, shard_stat

from .admission import SplitGuard, parse_training_row, required_text


PROTOCOL = "role-bound-exposure-v1"
TRAIN_ROLES = frozenset({"TOKENIZER_TRAIN", "PRETRAIN_TRAIN", "STAGE_TRAIN", "REPLAY_TRAIN", "TEACHER_TRAIN",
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
    if representation not in {"jsonl", "base_parquet", "dialogue_parquet", "protected_keys"}:
        raise ValueError("Unknown exposure source representation")
    if representation == "protected_keys" and role not in TEST_ROLES:
        raise ValueError("Redacted identity sources must be held-out Test")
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
    lifecycle = (identity.get("lifecycle") or {}).get("dataset")
    for row in identity.get("shards", ()):
        if lifecycle and row["split"] == "test":
            continue
        role = {"train": "PRETRAIN_TRAIN", "val": "STAGE_VALIDATION", "test": "PUBLIC_TEST"}[row["split"]]
        representation = "base_parquet" if Path(row["path"]).suffix == ".parquet" else "jsonl"
        if representation == "jsonl" and role == "PRETRAIN_TRAIN":
            role = "REPLAY_TRAIN"
        records.append(source_record(row["path"], row["sha256"], role, "cpt", representation=representation))
    if lifecycle:
        test = lifecycle["sealed_test_keys"]
        records.append(source_record(test["path"], test["sha256"], "SEALED_FINAL_TEST", "cpt",
                                     representation="protected_keys"))
        records.extend(source_record(row["path"], row["sha256"], "TOKENIZER_TRAIN", "cpt",
                                     representation="base_parquet") for row in lifecycle["train_shards"])
    return records


def checkpoint_history(metadata):
    """Trust only the selected checkpoint and the explicitly bound parent IDs."""
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint

    sources, unknown, strict_unknown, admissions, visited = [], [], [], {}, set()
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
            if local.get("strict") is not True or metadata.get("data_exposure_binding_version") != 1:
                strict_unknown.append(checkpoint_id)
            if proof := local.get("admission"):
                admissions[proof["report"]["path"]] = proof
        elif identity is not None:
            current = base_records(identity)
            sources.extend(current)
            roles = {item["data_role"] for item in current}
            if not (identity.get("isolation", {}).get("complete")
                    and {"PRETRAIN_TRAIN", "STAGE_VALIDATION"} <= roles and roles & TEST_ROLES):
                unknown.append(checkpoint_id)
            if (identity.get("lifecycle", {}).get("tokenizer", {}).get("status") != "PASS"
                    or "SEALED_FINAL_TEST" not in roles):
                strict_unknown.append(checkpoint_id)
            if proof := identity.get("lifecycle", {}).get("dataset"):
                admissions[proof["report"]["path"]] = proof
        elif stage.get("inputs"):
            settings = stage.get("settings", {})
            mode = stage.get("objective")
            mode = mode if mode in {"cpt", "rlvr"} else "distill" if mode in {"logits_kd", "response_ce"} else "dpo"
            sources.extend(native_record(label, row["path"], row["sha256"], mode)
                           for label, row in stage["inputs"].items() if label != "schedule")
            if settings.get("online_reward") or settings.get("continual_config") or stage.get("reference"):
                unknown.append(checkpoint_id)
            strict_unknown.append(checkpoint_id)
        else:
            unknown.append(checkpoint_id)
        parent = stage.get("source") or metadata.get("sft_parent") or metadata.get("data_exposure_parent")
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
    return {"protocol": PROTOCOL, "sources": sources, "unverified_checkpoints": unknown,
            "strict_unverified_checkpoints": list(dict.fromkeys([*unknown, *strict_unknown])),
            "admissions": list(admissions.values())}


def require_strict_history(history):
    if (not history or history.get("strict_unverified_checkpoints", True) or not history.get("admissions")
            or not any(item["data_role"] == "SEALED_FINAL_TEST" for item in history["sources"])):
        unknown = history.get("strict_unverified_checkpoints") if history else None
        raise ValueError(f"Strict data exposure ancestry is unverified: {unknown}")
    from nanochat.dataset_isolation import audit_split_isolation
    from nanochat.lifecycle_isolation import bind_report

    for proof in history["admissions"]:
        roots = {row["source"] for row in proof["train_shards"]}
        if len(roots) != 1:
            raise ValueError("Historical isolation proof needs one dataset root")
        if bind_report(proof["report"]["path"], audit_split_isolation(roots.pop(), check_text=False)) != proof:
            raise ValueError("Historical isolation proof changed")


def _base_rows(path):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        columns = [key for key in ("text", "turns", *LINEAGE_COLUMNS) if key in names]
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
                    yield row["text"], lineage_keys(row), turns[::2]


def _rows(source):
    path = Path(source["path"])
    representation = source["representation"]
    if representation == "dialogue_parquet":
        # The constructor scans all shards in a directory, so use the exact file instead.
        import pyarrow.parquet as pq
        from tasks.lccc import MESSAGES_COLUMN, parquet_dialogue

        with pq.ParquetFile(path) as parquet:
            chat_column = MESSAGES_COLUMN if MESSAGES_COLUMN in parquet.schema_arrow.names else "turns"
            fields = (chat_column, *LINEAGE_COLUMNS)
            columns = [name for name in fields if name in parquet.schema_arrow.names]
            for batch in parquet.iter_batches(columns=columns, batch_size=2048):
                for row in batch.to_pylist():
                    decision = parquet_dialogue(row)
                    if decision["status"] == "accepted":
                        del row[chat_column]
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
            held_out.update(lineage)
            held_out.add(("compact", compact_hash(text)))
            for prompt in (text, *turns):
                held_out.add(("prompt", prompt_key(prompt)))
                held_out.add(("compact_prompt", compact_hash(prompt)))
        return

    for line, keys in matching_base_rows(path, held_out):
        document_match = any(kind not in {"prompt", "compact", "compact_prompt"} for kind, _ in keys)
        reason = "document" if document_match else "prompt or compact"
        raise ValueError(f"Historical PRETRAIN_TRAIN {path}:{line}: Validation leakage ({reason})")


def matching_base_rows(path, protected_keys):
    """Stream the identities shared by a Base shard and the protected examples."""
    lineage_index, prompts, compact = set(), set(), {}
    for kind, value in protected_keys:
        if kind == "prompt":
            prompts.add(value)
        elif kind in {"compact", "compact_prompt"}:
            compact.setdefault(bytes.fromhex(value), []).append((kind, value))
        else:
            lineage_index.add((kind, value))
    for line, (text, lineage, turns) in enumerate(_base_rows(path), 1):
        matches = lineage_index.intersection(lineage)
        for value in (text, *turns):
            normalized = unicodedata.normalize("NFKC", required_text(value, "document or turn"))
            words = normalized.split()
            if prompts:
                prompt = hashlib.sha256(" ".join(words).encode()).digest()
                if prompt in prompts:
                    matches.add(("prompt", prompt))
            if compact:
                digest = hashlib.sha256("".join(words).casefold().encode()).digest()
                matches.update(compact.get(digest, ()))
        if matches:
            yield line, matches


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
        if item["representation"] == "protected_keys":
            with Path(path).open("r", encoding="utf-8") as stream:
                rows = json.load(stream)
            if not isinstance(rows, list):
                raise ValueError("Malformed sealed Test identity inventory")
            for kind, value, binary in rows:
                if not isinstance(kind, str) or not isinstance(value, str) or type(binary) is not bool:
                    raise ValueError("Malformed sealed Test identity")
                held_out.add((kind, bytes.fromhex(value) if binary else value))
        elif item["representation"] == "base_parquet":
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
