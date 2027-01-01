"""Bind MiniMind held-out prompt identities without reading the Test split."""

from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.session_identity import compact_hash
from nanochat.dataset import get_parquet_paths
from nanochat.training_routes.admission import parse_training_row, prompt_key, read_jsonl_snapshot


def prompt_identities(text):
    return {f"prompt_key:{prompt_key(text).hex()}", f"compact_hash:{compact_hash(text)}"}


def _local_bytes(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected a regular protection input: {path}")
    return path.read_bytes()


def _sft_val(root):
    from data.review_candidates import prompts
    from tasks.lccc import MESSAGES_COLUMN, parquet_dialogue

    root = Path(root).absolute()
    if root.resolve() != root or not (root / "val").is_dir():
        raise ValueError("Expected an explicit MiniMind SFT Val directory")
    coverage_path = root / "coverage.json"
    coverage_raw = _local_bytes(coverage_path)
    coverage = parse_training_row(coverage_raw)
    files = coverage.get("files")
    if not isinstance(files, dict):
        raise ValueError("SFT coverage receipt lacks shard digests")
    expected = {name: digest for name, digest in files.items() if name.startswith("val/")}
    paths = {Path(path).relative_to(root).as_posix(): Path(path) for path in get_parquet_paths("val", root)}
    if not expected or paths.keys() != expected.keys():
        raise ValueError("SFT Val shard inventory differs from its coverage receipt")

    identities, sample_ids = set(), set()
    for name, path in paths.items():
        raw = _local_bytes(path)
        if sha256(raw).hexdigest() != expected[name]:
            raise ValueError(f"SFT Val shard digest differs from the coverage receipt: {name}")
        with pq.ParquetFile(pa.BufferReader(raw)) as shard:
            if not {MESSAGES_COLUMN, "sample_id"} <= set(shard.schema_arrow.names):
                raise ValueError("Expected structured MiniMind SFT Val rows with sample IDs")
            for batch in shard.iter_batches(batch_size=256, columns=[MESSAGES_COLUMN, "sample_id"]):
                for row in batch.to_pylist():
                    sample_id = row["sample_id"]
                    if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in sample_ids:
                        raise ValueError("Missing or duplicate SFT Val sample ID")
                    sample_ids.add(sample_id)
                    questions = list(prompts(parquet_dialogue(row)))
                    if not questions:
                        raise ValueError("SFT Val example has no genuine user prompt")
                    for question in questions:
                        identities.update(prompt_identities(question))
    if not sample_ids or _local_bytes(coverage_path) != coverage_raw:
        raise ValueError("SFT Val protection is empty or its coverage receipt changed")
    return {"coverage_sha256": sha256(coverage_raw).hexdigest(), "rows": len(sample_ids), "files": expected}, identities


def _questions(path):
    path = Path(path).absolute()
    raw = _local_bytes(path)
    identities, count = set(), 0
    for row in read_jsonl_snapshot(raw, path):
        if set(row) != {"question"}:
            raise ValueError("Protected question rows require only a question field")
        identities.update(prompt_identities(row["question"]))
        count += 1
    if not count:
        raise ValueError("Protected question inventory is empty")
    return {"sha256": sha256(raw).hexdigest(), "rows": count}, identities


def load_protected_prompts(*, sft_val=None, questions=None):
    """Read only user-prompt identities and return their byte bindings."""
    sources, identities = {}, {}
    if sft_val is not None:
        sources["sft_val"], identities["sft_val"] = _sft_val(sft_val)
    if questions is not None:
        sources["questions"], identities["questions"] = _questions(questions)
    return sources, identities


def protected_prompt_hits(messages, protected):
    if not protected:
        return {}
    keys = set()
    for message in messages:
        if message["role"] == "user":
            keys.update(prompt_identities(message["content"]))
    return {name: sorted(overlap) for name, known in protected.items() if (overlap := keys & known)}
