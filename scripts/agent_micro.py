"""Small offline policy learning probe, with a two-way hidden observation.

Only the SFT writer replays demonstrations. At RL time the student must
generate both decisions. This diagnostic cannot establish generalization.
"""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

from data.agent_zh.views import reference, demonstration
from nanochat.agent.inference import fingerprint, offline
from nanochat.agent.protocol import serialize


def scenes(split, count, seed):
    rng = random.Random(f"{seed}/{split}")
    for i in range(count):
        world = f"{split}-{i:03}"
        value = rng.choice(("A", "B"))
        prompt = f"任务 {world}。可用工具 list 列出目录。报告唯一文件名。每轮仅输出工具 JSON，最后用 finish 回答。"
        env = dict(interactive=True, protocol_version=2, tools=["list"], files={value: world},
                   max_steps=2, goal=dict(answer=value, constraints=dict(steps=[dict(tool="list")])))
        ids = dict(split=split, sample_id=world, parent_id=world, group_id=world, semantic_cluster=world)
        meta = dict(**ids, difficulty=1, task_family="list_one", kind="tool", evaluation_slice="ID",
                    protocol_version=2, environment_version="sim-v2", template_version="micro-1",
                    environment_sha256=fingerprint(env))
        yield dict(**ids, prompt=prompt, environment=env, agent_metadata=meta, verifier="agent",
                   answer=serialize([dict(tool="list"), dict(tool="finish", answer=value)]),
                   difficulty=.1, domain="list_one")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--source-step", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=200, choices=range(1, 401), metavar="1..400")
    args = parser.parse_args()
    offline()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for split, count in (("train", 32), ("dev", 6), ("test", 12)):
        rows = list(scenes(split, count, args.seed))
        with (root/f"{split}.jsonl").open("x", encoding="utf-8") as out:
            for row in rows:
                print(serialize(row), file=out)
        if split != "test":
            with (root/f"sft-{split}.jsonl").open("x", encoding="utf-8") as out:
                for row in rows:
                    print(serialize(demonstration(row, reference(row), "sft")), file=out)
    common = [f"--device={args.device}", "--cuda-graph=off", "--attention-backend=sdpa",
              "--agent-audit", "--data-guard=reject", f"--seed={args.seed}"]
    subprocess.run([sys.executable, "-m", "scripts.distill_train", *common,
                    "--source-dir", str(args.source_dir), f"--source-step={args.source_step}",
                    "--output-dir", str(root/"cold"), f"--steps={args.steps}", "--lr=0.004",
                    "--train", str(root/"sft-train.jsonl"), "--validation", str(root/"sft-dev.jsonl")], check=True)
    command = [sys.executable, "-m", "scripts.agent_train", *common,
               "--source-dir", str(root/"cold"), f"--source-step={args.steps}", "--output-dir", str(root/"policy"),
               "--steps=4", "--save-every=1", "--lr=0.0001", "--group-size=8", "--reply-budget=48",
               "--temperature=0.65", "--dynamic-retries=2", "--accumulation-steps=2",
               "--train", str(root/"train.jsonl"), "--validation", str(root/"dev.jsonl")]
    (root/"command.json").write_text(json.dumps(command), encoding="utf-8")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
