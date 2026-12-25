"""Publish data, then freeze one deterministic native local-sft-v1 epoch."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from data.zh_skills.publish import encode, publish, source, training_rows
from nanochat.training_routes.admission import parse_training_row, SplitGuard


def freeze(config, root, tokenizer):
    from nanochat.local_recipe import build

    src = source(root)
    data = parse_training_row((Path(root) / "manifest.json").read_bytes())
    if data["config"] != config["data"]:
        raise ValueError("Data options differ from the published manifest")
    guard = SplitGuard("distill", reward=True)
    for split in ("dev", "train"):
        for row in training_rows(src, split):
            guard.check(row, split == "dev")
    spec = config["mixture"]
    if "sources" in spec or "seed" in spec or "field" in spec:
        raise ValueError("Source, field and seed are derived from the dataset")
    length = config["context"]
    if type(length) is not int or length < 1:
        raise ValueError("Invalid SFT context")
    options = dict(spec, sources=[src], field="task", seed=config["data"]["seed"])
    recipe, _, _ = build(options, tokenizer, length + 1)
    return recipe


def publish_file(output, value):
    """Publish a complete file without replacing another writer's version."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "ready"
        path.write_bytes(encode(value))
        os.link(path, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("data", "freeze"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    a = parser.parse_args(argv)
    cfg = parse_training_row(a.config.read_bytes())
    if a.action == "data":
        if a.recipe or a.tokenizer_dir:
            parser.error("Only freeze accepts --recipe or --tokenizer-dir")
        report = publish(cfg["data"], a.data)
    else:
        if not a.recipe:
            parser.error("freeze requires --recipe")
        from nanochat.tokenizer import RustBPETokenizer, get_tokenizer
        tok = (RustBPETokenizer.from_directory(a.tokenizer_dir,
                                               expected_sha256=os.getenv("NANOCHAT_TOKENIZER_SHA256"))
               if a.tokenizer_dir else get_tokenizer())
        plan = freeze(cfg, a.data, tok)
        publish_file(a.recipe, plan)
        report = {k: v for k, v in plan.items() if k not in ("indices", "spec")}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
