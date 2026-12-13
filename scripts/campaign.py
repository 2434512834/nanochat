"""Inspect and advance a durable local Base/SFT campaign."""

import argparse
import json
from pathlib import Path

from filelock import Timeout

from nanochat.campaign import Campaign, CampaignError, choose_resumable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    initialize = commands.add_parser("init")
    initialize.add_argument("--run-dir", type=Path, required=True)
    initialize.add_argument("--mode", choices=("fresh", "resume", "auto"), default="auto")
    initialize.add_argument("--model-tag", required=True)
    initialize.add_argument("--base-steps", type=int, required=True)
    initialize.add_argument("--sft-steps", type=int, required=True)
    initialize.add_argument("--settings-sha256", required=True)
    initialize.add_argument("--dataset-sha256", required=True)
    initialize.add_argument("--tokenizer-sha256", required=True)
    initialize.add_argument("--source-sha256", help="freeze the allowlisted source snapshot for resume")
    initialize.add_argument("--quality-policy", type=Path,
                            help="predeclared sealed-test threshold JSON; omit for diagnostic runs")
    for name in ("next", "find-base-report", "record-eval", "accept"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        if name == "find-base-report":
            command.add_argument("--split", default="test")
        elif name == "record-eval":
            command.add_argument("--stage", choices=("base_eval", "sft_eval"), required=True)
            command.add_argument("--report", type=Path, required=True)
    select = commands.add_parser("choose-resumable")
    select.add_argument("--root", type=Path, required=True)
    select.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        if args.command == "choose-resumable":
            print(choose_resumable(args.root, args.run_id))
            return 0
        campaign = Campaign(args.run_dir)
        with campaign.locked():
            if args.command == "init":
                quality_policy = (json.loads(args.quality_policy.read_text(encoding="utf-8"))
                                  if args.quality_policy is not None else None)
                campaign.open(
                    mode=args.mode, model_tag=args.model_tag,
                    base_steps=args.base_steps, sft_steps=args.sft_steps,
                    settings_sha256=args.settings_sha256,
                    dataset_sha256=args.dataset_sha256,
                    tokenizer_sha256=args.tokenizer_sha256,
                    source_sha256=args.source_sha256,
                    quality_policy=quality_policy,
                )
                print(campaign.manifest["run_id"])
            elif args.command == "next":
                action, step = campaign.next_action()
                print(action, "none" if step is None else step)
            elif args.command == "find-base-report":
                campaign.load()
                print(campaign.find_base_report(split=args.split))
            elif args.command == "record-eval":
                campaign.load()
                campaign.record_evaluation(args.stage, args.report)
                print("recorded")
            elif args.command == "accept":
                campaign.load()
                accepted = campaign.accept()
                print(campaign.root / "acceptance.json")
                if (not accepted["resumable"] or not accepted["inferable"]
                        or accepted["quality_passed"] is False):
                    parser.exit(3, "campaign: acceptance gate failed; inspect acceptance.json\n")
    except (CampaignError, Timeout, OSError, ValueError) as error:
        parser.exit(2, f"campaign: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
