"""Build, verify or distill an offline Chinese nanochat Agent dataset."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    from data.agent_zh import check, publish
    from data.agent_zh.generation import DEFAULTS, FAMILIES

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Replay and publish Agent, SFT, DPO and rule-KD views")
    from data.agent_zh.scenes import EXTENDED
    generate.add_argument("--episode-budget", type=int)
    generate.add_argument("--output", type=Path, required=True)
    for key, default in DEFAULTS.items():
        flag = "--" + key.replace("_", "-")
        if key == "task_family":
            generate.add_argument(flag, choices=sorted(FAMILIES | EXTENDED))
        else:
            generate.add_argument(flag, type=int if default is None else type(default), default=default)
    verify = commands.add_parser("check", help="Rebuild from seed and compare every view and digest")
    verify.add_argument("--input", type=Path, required=True)
    kd = commands.add_parser("distill", help="Verify actions sampled from a local Dense teacher or student")
    kd.add_argument("--teacher-format", choices=("native", "qwen"), default="native")
    kd.add_argument("--input", type=Path, required=True)
    kd.add_argument("--output", type=Path, required=True)
    kd.add_argument("--role", choices=("teacher", "student"), required=True)
    kd.add_argument("--source-dir", type=Path, required=True)
    kd.add_argument("--source-step", type=int, required=True)
    kd.add_argument("--attempts", type=int, default=1)
    kd.add_argument("--temperature", type=float, default=.8)
    kd.add_argument("--reply-budget", type=int, default=256)
    kd.add_argument("--episode-budget", type=int, default=1024)
    kd.add_argument("--seed", type=int, default=42)
    kd.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.command == "generate":
        config = {k: getattr(args, k) for k in DEFAULTS}
        if args.episode_budget is not None:
            config["episode_budget"] = args.episode_budget
        result = publish(config, args.output)
    elif args.command == "check":
        result = check(args.input)
    else:
        from data.agent_zh.distill import distill
        from nanochat.agent.inference import ModelResponder, offline
        offline()
        if args.teacher_format == "qwen":
            from data.agent_zh.distill import QwenTeacher
            if args.role != "teacher":
                parser.error("Qwen is only available as an offline teacher")
            model = QwenTeacher(args.source_dir, args.source_step, args.device, args.temperature,
                                args.reply_budget, args.episode_budget)
        else:
            model = ModelResponder.from_checkpoint(
                args.source_dir, args.source_step, device=args.device, temperature=args.temperature,
                seed=args.seed, reply_budget=args.reply_budget, episode_budget=args.episode_budget)
        result = distill(args.input, args.output, model, role=args.role, attempts=args.attempts, seed=args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("ready", True):
        raise SystemExit("At least one KD split has no verified demonstrations. See failures.jsonl")


if __name__ == "__main__":
    main()
