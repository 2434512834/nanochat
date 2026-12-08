"""Copy and verify a prepared tokenizer into an isolated training run."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", required=True)
    args = parser.parse_args()
    target = args.output_dir
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    original, _ = load_tokenizer_from_dir(args.source)
    if original.semantic_fingerprint != args.expected:
        raise ValueError("source tokenizer identity differs from the pipeline configuration")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".tokenizer-import-") as tmp:
        staged = Path(tmp) / "tokenizer"
        staged.mkdir()
        for name in original.sidecar_identity["files"]:
            shutil.copyfile(Path(original.artifact_dir) / name, staged / name)
        copied, _ = load_tokenizer_from_dir(staged)
        def files(tokenizer):
            return {name: (record["bytes"], record["sha256"])
                    for name, record in tokenizer.sidecar_identity["files"].items()}

        if copied.semantic_fingerprint != args.expected or files(copied) != files(original):
            raise ValueError("copied tokenizer bytes differ from source")
        staged.rename(target)


if __name__ == "__main__":
    main()
