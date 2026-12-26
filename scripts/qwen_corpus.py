"""Build a fixed offline KDConv film subsample, dropping duplicate dialogs."""

from pathlib import Path
import json
import unicodedata
import hashlib
import argparse


def build(source, out):
    seen = set()
    data = {}
    for split in ("train", "dev", "test"):
        values = {}
        for item in json.loads(
            (source / (split + ".json")).read_text(encoding="utf-8")
        ):
            text = "\n".join(m["message"] for m in item["messages"])
            normalized = " ".join(unicodedata.normalize("NFKC", text).split())
            if not normalized:
                continue
            digest = hashlib.sha256(normalized.encode()).hexdigest()
            if digest not in seen:
                values[digest] = text
            seen.add(digest)
        if len(values) < 32:
            raise ValueError(f"Insufficient unique {split} samples")
        print(split, len(values))
        data["valid" if split == "dev" else split] = dict(list(values.items())[:32])
    with (out / "corpus.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.source, args.output)
