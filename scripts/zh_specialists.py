"""Publish opt-in specialist training views. This command never starts a trainer."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.zh_skills.curriculum import SPLITS
from data.zh_skills.publish import encode
from data.zh_skills.specialists import VERSION, TASKS, generate_specialists
from data.zh_skills.specialists.code import offline_code
from nanochat.training_routes.admission import parse_training_row


def groups(config):
    if set(config) - {"code_source"} != {"seed", "language", "length_range", "splits", "tasks"}:
        raise ValueError("Expected seed, language, length_range, splits and tasks")
    splits = config["splits"]
    tasks = config["tasks"]
    if (not isinstance(tasks, dict) or not tasks or set(tasks) - set(TASKS)
            or not isinstance(splits, dict) or set(splits) != set(SPLITS)):
        raise ValueError("Expected a nonempty task map and train/dev/test/ood plans")
    frames, entities, seen = set(), set(), set()
    for split in SPLITS:
        spec = splits[split]
        if (not isinstance(spec, dict) or set(spec) - {"sample_count", "template_family", "difficulty",
                                                       "number_range", "entity_pool"}
                or not {"sample_count", "template_family", "number_range"} <= set(spec)):
            raise ValueError(f"Invalid plan for {split}")
        frame = spec["template_family"]
        if not isinstance(frame, str) or frame in frames:
            raise ValueError("Use a different template family for each split")
        frames.add(frame)
        names = set(spec.get("entity_pool", []))
        if entities.intersection(names):
            raise ValueError("An entity occurs in multiple custom split pools")
        entities.update(names)
        for task, options in tasks.items():
            if not isinstance(options, dict) or set(options) - {"language_control", "output_format"}:
                raise ValueError(f"Unsupported specialist options for {task}")
            yield from generate_specialists(seed=config["seed"], language=config["language"],
                                            length_range=config["length_range"], task_family=task,
                                            _seen=seen, split=split, **spec, **options)
    if "code_source" in config:
        source = config["code_source"]
        if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
            raise ValueError("code_source requires path and sha256")
        with Path(source["path"]).open("rb") as stream:
            for row in offline_code(stream, source["sha256"], seen):
                yield [row]


def views(row):
    split, task = row["split"], row["task"]
    yield f"{split}.jsonl", row
    if split not in ("train", "dev"):
        return
    projected = dict(messages=row["messages"], split=split, task=task, domain=row["skill"],
                     sample_id=row["id"], group_id=row["group_id"], document_id=row["group_id"],
                     difficulty=row["difficulty"])
    yield f"sft/{split}.jsonl", projected
    if row["scoring"] == "exact":
        yield f"rlvr/{split}.jsonl", dict(messages=row["messages"], verifier="exact", split=split,
                                          difficulty=(row["level"] - 1)/4, domain=task,
                                          sample_id=row["id"], group_id=row["group_id"])


def publish(config, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging = Path(temp) / "specialists"
        files, hashes, counts, group_ids = {}, {}, Counter(), set()
        stats = {split: {} for split in SPLITS}
        with ExitStack() as stack:
            for group in groups(config):
                first = group[0]
                stat = stats[first["split"]].setdefault(first["task"], Counter())
                stat.update(groups=int(first["group_id"] not in group_ids), samples=len(group))
                group_ids.add(first["group_id"])
                for row in group:
                    for name, item in views(row):
                        if name not in files:
                            file = staging / name
                            file.parent.mkdir(parents=True, exist_ok=True)
                            files[name] = stack.enter_context(file.open("xb"))
                            hashes[name] = sha256()
                        raw = encode(item)
                        files[name].write(raw)
                        hashes[name].update(raw)
                        counts[name] += 1
        # Optional complete single-exposure local recipe. Freeze later with the real tokenizer.
        weights = {task: value["samples"] for task, value in stats["train"].items()}
        recipe = dict(seed=config["seed"], field="task", weights=weights, samples=sum(weights.values()),
                      sources=[dict(id="specialists", kind="jsonl", path=str(output.resolve() / "sft"))],
                      caps=dict(sample_id=1, content=1, cluster=1))
        payload = encode(recipe)
        (staging / "sft_spec.json").write_bytes(payload)
        hashes["sft_spec.json"] = sha256(payload)
        manifest = dict(version=VERSION, config=config, stats=stats, counts=counts,
                        files={name: value.hexdigest() for name, value in hashes.items()})
        (staging / "manifest.json").write_bytes(encode(manifest))
        staging.rename(output)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(parse_training_row(args.config.read_bytes()), args.output)


if __name__ == "__main__":
    main()
