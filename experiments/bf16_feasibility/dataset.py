"""Prepare fixed little-endian character-token files from a local text file."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(raw, target, cfg):
    target.mkdir(parents=True, exist_ok=True)
    text = raw.read_bytes().decode("utf-8")
    chars = sorted(set(text))
    assert len(chars) == cfg["vocab"], len(chars)
    stoi = {char: index for index, char in enumerate(chars)}
    cut = int(0.9 * len(text))
    splits = {"train": text[:cut], "val": text[cut:]}
    files = {}
    for split, source in splits.items():
        count = cfg[f"{split}_tokens"]
        if len(source) < count:
            raise ValueError(f"{split} only has {len(source)} characters")
        name = f"{split}.bin"
        np.fromiter((stoi[c] for c in source[:count]), dtype="<u2", count=count).tofile(target / name)
        files[name] = sha(target / name)
    (target / "characters.json").write_text(json.dumps({"itos": chars, "stoi": stoi},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    files["characters.json"] = sha(target / "characters.json")
    metadata = {"raw_sha256": sha(raw), "files_sha256": files, "split_at": cut,
                "seed": cfg["seed"], "slice": "prefix of each 90/10 character partition"}
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load(target):
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    for name, digest in metadata["files_sha256"].items():
        if sha(target / name) != digest:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    return tuple(torch.from_numpy(np.fromfile(target / f"{split}.bin", dtype="<u2").astype(np.int64))
                 for split in ("train", "val"))


def batch(data, starts, context, device):
    span = data[starts[:, None] + torch.arange(context + 1)]
    span = span.to(device, non_blocking=False)
    return span[:, :-1].contiguous(), span[:, 1:].contiguous()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    prepare(args.raw, args.target, json.loads(args.config.read_text()))
