"""Convert a trusted local tokenizer.pkl into a new canonical tokenizer directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock

from nanochat.tokenizer import (
    RustBPETokenizer, TOKENIZER_BYTES_FILENAME, TOKENIZER_MANIFEST_FILENAME,
    TOKENIZER_SNAPSHOT_FILENAME, get_token_bytes,
)


def _file_record(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "size": size}


def migrate_tokenizer_snapshot(source_dir, target_dir, *, trust_local_pickle=False):
    if trust_local_pickle is not True:
        raise ValueError("Migration requires --trust-local-pickle for the original local tokenizer.pkl.")
    source, target = Path(source_dir).resolve(), Path(target_dir).resolve()
    if source == target:
        raise ValueError("Migration requires a different, new target directory.")
    if os.path.lexists(target):
        raise FileExistsError(f"Tokenizer target already exists: {target}")
    original_pickle = source / "tokenizer.pkl"
    pickle_record = _file_record(original_pickle)
    tokenizer = RustBPETokenizer.from_trusted_legacy_directory(source)
    if _file_record(original_pickle) != pickle_record:
        raise ValueError("Original tokenizer.pkl changed during migration.")
    snapshot = tokenizer.to_snapshot_bytes()
    digest = hashlib.sha256(snapshot).hexdigest()
    versions = tokenizer.get_encoding_versions()
    vocab_size = tokenizer.get_vocab_size()
    restored = RustBPETokenizer.from_snapshot_bytes(
        snapshot, expected_vocab_size=vocab_size, versions=versions, allow_legacy_pattern=True,
    )
    texts = ["Hello 012345", "中文 e\u0301 🙂\r\n", "<|assistant_end|>", ""]
    if tokenizer.encode(texts) != restored.encode(texts):
        raise ValueError("Canonical tokenizer does not reproduce the original encoding.")

    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target.parent / f".{target.name}.tokenizer-migration.lock")), \
            TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as staging:
        if os.path.lexists(target):
            raise FileExistsError(f"Tokenizer target already exists: {target}")
        stage = Path(staging) / "tokenizer"
        restored.save(stage)
        torch.save(get_token_bytes(tokenizer=restored), stage / TOKENIZER_BYTES_FILENAME)
        provenance = {"type": "trusted_local_pickle", "original_pickle": pickle_record}
        historical_manifest = source / TOKENIZER_MANIFEST_FILENAME
        if historical_manifest.is_file():
            with historical_manifest.open("rb") as stream:
                original = stream.read(4 * 1024**2 + 1)
            if len(original) > 4 * 1024**2:
                raise ValueError("Original tokenizer manifest is too large to preserve.")
            backup = stage / "legacy_training_manifest.json"
            backup.write_bytes(original)
            provenance["original_manifest"] = {"file": backup.name, **_file_record(backup)}
        manifest = {
            "schema_version": 2,
            "tokenizer_snapshot_sha256": digest,
            "actual_vocab_size": vocab_size,
            "encoding_versions": versions,
            "outputs": {name: _file_record(stage / name)
                        for name in (TOKENIZER_SNAPSHOT_FILENAME, TOKENIZER_BYTES_FILENAME)},
            "migration": provenance,
        }
        (stage / TOKENIZER_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8",
        )
        verified = RustBPETokenizer.from_directory(stage, expected_sha256=digest)
        if verified.to_snapshot_bytes() != snapshot:
            raise ValueError("Published tokenizer snapshot differs from the canonical migration result.")
        os.rename(stage, target)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--trust-local-pickle", action="store_true")
    args = parser.parse_args()
    try:
        digest = migrate_tokenizer_snapshot(args.source_dir, args.target_dir,
                                            trust_local_pickle=args.trust_local_pickle)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"directory": str(args.target_dir), "tokenizer_snapshot_sha256": digest}))


if __name__ == "__main__":
    main()
