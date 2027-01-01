"""Process already collected observations. No model loading or training."""
import argparse
from pathlib import Path

from nanochat.training_ops.curriculum import Controller, regression_guard, replay_weights
from nanochat.training_ops.learning import diagnose
from nanochat.training_routes.admission import parse_training_row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("diagnose", "guard", "advance", "replay", "agent", "rollouts"))
    parser.add_argument("--policy", type=Path, default=Path("configs/training/learning_policy.json"))
    parser.add_argument("--stage", default="sft")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    policy = parse_training_row(args.policy.read_bytes())
    data = parse_training_row(args.input.read_bytes())
    if args.action == "diagnose":
        for item in data["history"]:
            if "sft_metrics" in item:
                item["teacher_forcing_by_task"] = item.pop("sft_metrics")["teacher_forcing_by_task"]
            for path in item.pop("reports", []):
                report = parse_training_row((args.input.parent / path).read_bytes())
                item.setdefault("evaluations", []).append(report)
        result = diagnose(data["history"], policy["diagnostics"])
    elif args.action == "agent":
        result = Controller(policy["curriculum"], state=data.get("state")).agent_phase()
    elif args.action == "rollouts":
        from nanochat.local_recipe import digest
        controller = Controller(policy["curriculum"], state=data.get("state"))
        result = dict(groups=controller.rollout_groups(data["rows"], seed=data["seed"], budget=data["budget"]),
                      data_sha256=digest(data["rows"]), curriculum=controller.state_dict())
    elif args.action == "advance":
        controller = Controller(policy["curriculum"], state=data.get("state"))
        controller.advance(steps=data["steps"], tokens=data["tokens"], observation=data.get("observation"))
        if "hard" in data:
            controller.record_hard(data["hard"])
        result = dict(config=controller.config, state=controller.state_dict())
    elif args.action == "replay":
        result = dict(field="source_id", weights=replay_weights(
            policy["stages"][args.stage], data["current"], data["history"]))
    else:
        result = regression_guard(policy["stages"][args.stage], data["before"], data["after"])
    from scripts.training_ops import publish
    publish(args.output, result)


if __name__ == "__main__":
    main()
