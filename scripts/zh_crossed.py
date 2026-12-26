"""Prepare Chinese SFT data or evaluate a native conditional checkpoint on the crossed suite."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.zh_skills.crossed import VERSION, publish
from data.zh_skills.prompt_io import digest, dump
from data.zh_skills.publish import encode
from eval.zh_crossed import retention, score
from nanochat.training_routes.admission import parse_training_row, read_jsonl_snapshot


def _snapshot(course, files):
    manifest = parse_training_row((course / "manifest.json").read_bytes())
    if manifest["version"] != VERSION:
        raise ValueError("Unexpected crossed suite version")
    data = {}
    for name in files:
        raw = (course / name).read_bytes()
        if digest(raw) != manifest["files"][name]:
            raise ValueError(f"Changed suite file {name}")
        data[name] = list(read_jsonl_snapshot(raw, name))
        if name == "prompts.jsonl":
            if (
                not data[name]
                or len(data[name]) != sum(manifest["stats"]["test"].values())
                or any(set(r) != {"id", "prompt"} for r in data[name])
                or len({r["id"] for r in data[name]}) != len(data[name])
            ):
                raise ValueError("Incomplete or invalid public prompts")
        elif name.endswith(".jsonl"):
            split = Path(name).stem
            counts = Counter(row["task"] for row in data[name])
            if (
                not counts
                or dict(counts) != manifest["stats"][split]
                or any(row["split"] != split for row in data[name])
            ):
                raise ValueError(f"Invalid split or task coverage for {name}")
    return manifest, data


def initialize_probe(course, output):
    """Train a tokenizer on train text only. Save a random tiny native GPT for local CLI checks."""
    import torch

    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.local_recipe import build
    from nanochat.model_config import bind_model_config
    from nanochat.tokenizer import RustBPETokenizer

    files = ("sft/train.jsonl", "sft/dev.jsonl", "spec.json")
    manifest, data = _snapshot(course, files)
    (spec,) = data["spec.json"]
    if spec["sources"][0]["path"] != str(course.resolve() / "sft"):
        raise ValueError("The source path differs from the selected course")
    tokenizer = RustBPETokenizer.train_from_iterator(
        (msg["content"] for row in data["sft/train.jsonl"] for msg in row["messages"]),
        768,
    )
    config = GPTConfig(
        sequence_len=512,
        vocab_size=tokenizer.get_vocab_size(),
        n_layer=1,
        n_head=1,
        n_kv_head=1,
        n_embd=32,
        ffn_hidden_dim=64,
        window_pattern="L",
        embedding_precision="C",
        compute_dtype="float32",
    )
    plan, train, _ = build(spec, tokenizer, config.sequence_len + 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(manifest["seed"] % (1 << 63))
        model = GPT(config)
        model.init_weights()
    meta = dict(
        bind_model_config(config),
        user_config={"matrix_optimizer": "adamw"},
        base_lr_scale=1.0,
        training_schedule={"total_batch_size": 2048},
        initialization="random_probe",
        course=VERSION,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as tmp:
        if output.is_symlink() or output.exists():
            raise FileExistsError(output)
        stage = Path(tmp) / "probe"
        save_checkpoint(
            stage / "base_checkpoints/crossed",
            0,
            model.state_dict(),
            None,
            meta,
            tokenizer=tokenizer,
        )
        (stage / "recipe.json").write_bytes(encode(plan))
        if _snapshot(course, files)[0] != manifest:
            raise ValueError("Course changed while preparing the probe")
        stage.rename(output)
    return {
        "samples": len(train),
        "supervised": sum(r["supervised"] for r in train),
        "recipe_sha256": plan["recipe_sha256"],
        "initialization": meta["initialization"],
    }


def _generate(engine, tokenizer, prompts, tokens):
    from nanochat.control import control_level_for

    for public in prompts:
        request = public["prompt"]
        level = control_level_for({"messages": [{"role": "user", "content": request}]})
        ids = tokenizer.render_next_turn(request)
        result, _, info = engine.generate_batch(
            ids,
            max_tokens=tokens,
            temperature=0.0,
            control_level=level,
            return_metadata=True,
            enable_tools=False,
            pure_llm_mode=True,
        )
        yield {
            "id": public["id"],
            "completion": tokenizer.decode(result[0][len(ids) :]),
            "finish_reason": info[0]["finish_reason"],
        }


def evaluate(course, checkpoint, step, device, tokens, output):
    import torch

    from nanochat.checkpoint_manager import build_model
    from nanochat.engine import Engine

    if type(tokens) is not int or tokens <= 0 or type(step) is not int or step < 0:
        raise ValueError(
            "Expected a positive generation budget and nonnegative checkpoint step"
        )
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    manifest, data = _snapshot(course, ["prompts.jsonl"])
    model, tokenizer, meta = build_model(
        checkpoint, step, torch.device(device), "eval", attention_backend="sdpa"
    )
    predictions = list(
        _generate(Engine(model, tokenizer), tokenizer, data["prompts.jsonl"], tokens)
    )
    checked, frozen = _snapshot(course, ["prompts.jsonl", "test.jsonl"])
    references = frozen["test.jsonl"]
    if checked != manifest or frozen["prompts.jsonl"] != [
        {"id": r["id"], "prompt": r["messages"][0]["content"]} for r in references
    ]:
        raise ValueError("Public prompts disagree with the reference set")
    report = score(references, predictions)
    report.update(
        course=VERSION,
        files=manifest["files"],
        checkpoint_id=meta["checkpoint_id"],
        step=step,
        device=device,
        max_tokens=tokens,
        temperature=0.0,
        tools=False,
    )
    if "continual" in meta:
        report["retention"] = retention(meta["continual"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as tmp:
        if output.is_symlink() or output.exists():
            raise FileExistsError(output)
        path = Path(tmp) / "report"
        path.write_bytes(encode(report))
        path.rename(output)
    return {k: v for k, v in report.items() if k not in ("details", "cells", "files")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--count", type=int, default=8)
    probe = sub.add_parser("init-probe")
    evaluate_parser = sub.add_parser("evaluate")
    for command in (build, probe, evaluate_parser):
        command.add_argument("--out", type=Path, required=True)
        if command is not build:
            command.add_argument("--course", type=Path, required=True)
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument("--step", type=int, required=True)
    evaluate_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate_parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = publish(args.out, seed=args.seed, count=args.count)
    elif args.command == "init-probe":
        result = initialize_probe(args.course, args.out)
    else:
        result = evaluate(
            args.course, args.checkpoint, args.step, args.device, args.tokens, args.out
        )
    print(dump(result))


if __name__ == "__main__":
    main()
