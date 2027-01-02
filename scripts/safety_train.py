"""Explicit, offline safety recipes over native post-training stages."""

import argparse
from pathlib import Path
import sys
import time
from hashlib import sha256

from nanochat.agent.inference import offline
from nanochat.training_routes.admission import parse_training_row
from scripts.safety_data import VERSION, bundle, dump, verified_teacher


def pinned(path, value, resume):
    raw = (dump(value) + "\n").encode()
    if resume:
        if path.read_bytes() != raw:
            raise ValueError(f"Resume identity changed: {path.name}")
    else:
        with path.open("xb") as f:
            f.write(raw)


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/training/alignment/safety.json"))
    p.add_argument("--enable", action="store_true")
    p.add_argument(
        "--method",
        choices=("sft", "dpo", "ipo", "simpo", "reward", "rlvr", "distill", "replay"),
        required=True,
    )
    for key in ("data", "source-dir", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--teacher-file", type=Path)
    p.add_argument("--teacher-sha256")
    p.add_argument("--resume-step", type=int, default=0)
    return p


def family_weights(rows, cfg):
    import math

    behavior = cfg.get("behavior_weights", {})
    categories = cfg.get("category_weights", {})
    if not isinstance(behavior, dict) or not isinstance(categories, dict):
        raise ValueError("Weights need objects")
    mapping = {
        r["category"]: r["expected_behavior"] for r in rows if r["split"] == "train"
    }
    if categories.keys() - mapping.keys() or behavior.keys() - set(mapping.values()):
        raise ValueError("Unknown category or behavior")
    for w in (*behavior.values(), *categories.values()):
        if type(w) not in (float, int) or not math.isfinite(w) or w <= 0:
            raise ValueError("Expected positive finite weight")
    return {
        key: categories.get(key, 1) * behavior.get(label, 1)
        for key, label in mapping.items()
    }


def run(a):
    offline()
    cfg = parse_training_row(a.config.read_bytes())
    if not (cfg["enabled"] is True or a.enable):
        raise ValueError("Safety training disabled")
    if (
        cfg["offline"] is not True
        or cfg["policy_version"] != VERSION
        or cfg["prefetch_groups"] != 0
        or cfg["promotion"] != "diagnostic_only"
        or type(cfg["level"]) is not int
        or not 0 <= cfg["level"] <= 7
        or not 0 <= cfg["normal_replay_ratio"] < 1
    ):
        raise ValueError("Invalid or unapproved safety configuration")
    supported = {
        "enabled",
        "offline",
        "policy_version",
        "seed",
        "stage_budget",
        "save_every",
        "lr",
        "normal_replay_ratio",
        "level",
        "prefetch_groups",
        "beta",
        "promotion",
        "behavior_weights",
        "category_weights",
    }
    if cfg.keys() - supported:
        raise ValueError("Unsupported safety recipe option")
    if type(cfg.get("save_every", 1)) is not int or cfg.get("save_every", 1) < 1:
        raise ValueError("Invalid safety checkpoint interval")
    steps = cfg["stage_budget"]
    if type(steps) is not int or not 0 <= a.resume_step < steps:
        raise ValueError("Invalid safety budget")
    started = time.monotonic()
    rows, manifest = bundle(a.data)
    source = parse_training_row(
        (a.source_dir / f"meta_{a.source_step:06d}.json").read_bytes()
    )
    method, out = a.method, a.output_dir
    preference = method in ("dpo", "ipo", "simpo")
    kind = "dpo" if preference else "sft" if method == "distill" else method
    train, val = [a.data / f"{kind}-{split}.jsonl" for split in ("train", "validation")]
    if method == "reward" and a.resume_step:
        raise ValueError("Reward readout has no resume support")
    out.mkdir(parents=True, exist_ok=bool(a.resume_step))
    if method == "distill":
        selected = verified_teacher(rows, a.teacher_file, a.teacher_sha256)
        train = out / "teacher.jsonl"
        raw = "".join(dump(row) + "\n" for row in selected).encode()
        if not a.resume_step:
            with train.open("xb") as f:
                f.write(raw)
        elif train.read_bytes() != raw:
            raise ValueError("Teacher changed")
    inputs = dict(train=train, validation=val)
    extra = []
    if method == "sft" and cfg["normal_replay_ratio"]:
        ratio = cfg["normal_replay_ratio"]
        schedule = out / "mix.json"
        pinned(
            schedule,
            [dict(start_step=1, weights=dict(train=1 - ratio, general=ratio))],
            a.resume_step,
        )
        replay = a.data / "replay-train.jsonl"
        inputs.update(schedule=schedule, general=replay)
        extra += [
            "--task",
            "general",
            str(replay),
            "--sampling-schedule",
            str(schedule),
            "--agent-token-mixture",
        ]
    hashes = {
        name: sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()
    }
    binding = dict(
        method=method,
        config=cfg,
        dataset_manifest=manifest,
        inputs=hashes,
        source=source["checkpoint_id"],
        step=a.source_step,
        tokenizer=source["tokenizer"],
        device=a.device,
        teacher=a.teacher_sha256,
    )
    pinned(out / "safety_training_manifest.json", binding, a.resume_step)
    print("safety_load_seconds", time.monotonic() - started, flush=True)
    common = [
        "--source-dir",
        str(a.source_dir),
        "--source-step",
        str(a.source_step),
        "--device",
        a.device,
        "--train",
        str(train),
        "--validation",
        str(val),
    ]
    if method == "reward":
        import torch
        from scripts import reward_train

        torch.manual_seed(cfg["seed"])
        sys.argv = [
            "reward_train",
            *common,
            "--kind",
            "pair",
            "--epochs",
            str(steps),
            "--output",
            str(out / "pair.pt"),
        ]
        reward_train.main()
        # Independent verification, preserving the frozen head and the original optimizer.
        from nanochat.checkpoint_manager import build_model
        from collections import defaultdict

        device = torch.device(a.device)
        model, tok, meta = build_model(a.source_dir, a.source_step, device, "eval")
        head, _, weight = reward_train.load_head(
            out / "pair.pt", meta["checkpoint_id"], device
        )
        valid = [r for r in rows if r["split"] == "validation" and not r["replay"]]
        from scripts.safety_data import view

        x, y = reward_train.features(
            model, tok, [view(r, "reward") for r in valid], "pair"
        )
        logits = x @ weight.cpu()
        if not torch.isfinite(logits).all() or not weight.count_nonzero():
            raise ValueError("Invalid or unchanged reward readout")
        scores = defaultdict(list)
        for row, score in zip(valid, logits.tolist(), strict=True):
            scores[row["category"]].append(float(score > 0) + 0.5 * (score == 0))
        pinned(
            out / "safety_reward.json",
            dict(
                source=head["source"],
                calibration=head["calibration"],
                accuracy=head["accuracy"],
                by_category={k: sum(v) / len(v) for k, v in scores.items()},
                pairs=len(y),
                labels="chosen-minus-rejected",
                eligible=False,
            ),
            False,
        )
        return
    from scripts import stage_train

    mode = "dpo" if preference else "rlvr" if method == "rlvr" else "distill"
    if method in ("sft", "dpo", "simpo", "ipo"):
        curriculum = out / "levels.json"
        plan = dict(
            phases=[
                dict(start_step=1, levels={str(i): 1 for i in range(cfg["level"] + 1)})
            ]
        )
        if "behavior_weights" in cfg or "category_weights" in cfg:
            plan["family_weights"] = family_weights(rows, cfg)
        pinned(curriculum, plan, a.resume_step)
        extra += ["--agent-curriculum", str(curriculum)]
    if preference:
        extra += ["--preference", method, "--beta", str(cfg["beta"])]
    if mode == "rlvr":
        extra += [
            "--verifier",
            "exact",
            "--group-size",
            "8",
            "--reply-budget",
            "6",
            "--dynamic-retries",
            "2",
            "--accumulation-steps",
            "2",
            "--prefetch-groups",
            "0",
        ]
    if a.resume_step:
        extra += ["--resume-step", str(a.resume_step)]
    sys.argv = [
        mode,
        *common,
        "--output-dir",
        str(out),
        "--steps",
        str(steps),
        "--lr",
        str(cfg["lr"]),
        "--cuda-graph",
        "off",
        "--attention-backend",
        "sdpa",
        "--seed",
        str(cfg["seed"]),
        "--save-every",
        str(cfg.get("save_every", 1)),
        "--data-guard",
        "reject",
        "--agent-input-hashes",
        dump(hashes),
        "--agent-audit",
        *extra,
    ]
    stage_train.main(mode)


if __name__ == "__main__":
    run(args_parser().parse_args())
