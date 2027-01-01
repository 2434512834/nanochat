"""Compile optional Chinese post-training views into the native formal v1 pipeline."""

import argparse
from hashlib import sha256
from pathlib import Path

from data.zh_skills.publish import manifest_kind
from nanochat.training_routes.admission import parse_training_row
from scripts.zh_curriculum import publish_file

MODES = {"reasoning": "distill", "preference": "dpo", "rlvr": "rlvr", "agent": "agent"}


def compile_post(cfg, root, source, output, selected):
    # Native distill without a teacher is the hard-label response CE used
    # for cold-start demonstrations. This is not a teacher-model KD result.
    path = root / "manifest.json"
    snapshot = path.read_bytes()
    manifest = parse_training_row(snapshot)
    kind = manifest_kind(manifest)
    if not selected or len(set(selected)) != len(selected) or set(selected) - MODES.keys():
        raise ValueError("Select distinct post-training stages")
    stages = []
    for name in selected:
        args = [f"--device={cfg['device']}", f"--seed={cfg['seed']}", "--cuda-graph=off",
                f"--compute-dtype={cfg['compute_dtype']}", f"--save-every={cfg['save_every']}"]
        expected = {}
        for split, flag in (("train", "train"), ("dev", "validation")):
            key = f"{name}/{split}.jsonl"
            file = root / key
            if (file.resolve() != file or manifest["counts"].get(key, 0) < 1
                    or sha256(file.read_bytes()).hexdigest() != manifest["files"][key]):
                raise ValueError(f"Missing or changed post-training view {key}")
            expected[flag] = manifest["files"][key]
            args.append(f"--{flag}={file}")
        if name == "reasoning":
            args.extend(["--lr=0.000005", "--response-active-only"])
        if name in ("rlvr", "agent"):
            budget = cfg.get("reply_budget", 256)
            if type(budget) is not int or budget < 2:
                raise ValueError("Invalid post-training reply budget")
            args.extend(["--group-size=4", f"--reply-budget={budget}"])
        if name == "rlvr" and kind == "tracks":
            args.append("--verifier=mixed")
        if name == "agent":
            args.append("--episode-budget=1536")
        stages.append(dict(name=name, mode=MODES[name], steps=cfg["steps"][name], args=args,
                           gates=cfg["gates"][name], expected_data_sha256=expected,
                           output_dir=str(output / name)))
    if path.is_symlink() or path.read_bytes() != snapshot:
        raise ValueError("Changed post-training manifest")
    return dict(version=1, profile="formal", source=source, stages=stages)


def main(argv=None):
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/training/zh_post.json"))
    p.add_argument("--stages", nargs="+", choices=tuple(MODES), required=True)
    a = p.parse_args(argv)
    cfg = parse_training_row(a.config.read_bytes())
    parent = a.source_dir.resolve()
    meta = _verify_candidate_checkpoint(parent, a.source_step, purpose="model")
    source = dict(dir=str(parent), step=a.source_step, checkpoint_id=meta["checkpoint_id"])
    plan = compile_post(cfg, a.data.resolve(), source, a.output.resolve(), a.stages)
    a.output.mkdir(parents=True, exist_ok=False)
    publish_file(a.output / "pipeline.json", plan)


if __name__ == "__main__":
    main()
