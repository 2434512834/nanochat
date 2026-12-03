"""Import a validated tokenizer into an independent, fresh run directory."""

import argparse
import tempfile
from pathlib import Path

from nanochat.fingerprints import stable_file_snapshot, require_unchanged_file_snapshot
from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir, resolve_tokenizer_dir


def reuse_tokenizer(source, output):
    source = Path(resolve_tokenizer_dir(source))
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Tokenizer destination already exists: {output}")
    original, _ = load_tokenizer_from_dir(source)
    identities = original.sidecar_identity["files"]
    with tempfile.TemporaryDirectory(prefix=".tokenizer-import-", dir=output.parent) as temp:
        staging = Path(temp) / "tokenizer"
        staging.mkdir()
        for name, expected in identities.items():
            payload, identity = stable_file_snapshot(source / name)
            if identity != expected:
                raise RuntimeError(f"Tokenizer source changed during import: {name}")
            (staging / name).write_bytes(payload)
        copied, _ = load_tokenizer_from_dir(staging)
        if copied.semantic_fingerprint != original.semantic_fingerprint:
            raise RuntimeError("Copied tokenizer fingerprint differs from source")
        for name, expected in identities.items():
            require_unchanged_file_snapshot(source / name, expected)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Tokenizer destination already exists: {output}")
        staging.rename(output)
    return original.semantic_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(f"Imported tokenizer: {reuse_tokenizer(args.source, args.output)}")


if __name__ == "__main__":
    main()
