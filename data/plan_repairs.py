"""Small, disjoint supervised and preference sets for planning and revision."""
import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from nanochat.reasoning.planning import Plan
from nanochat.reasoning.scaling import revision_prompt

# Public evaluation tasks are separate from both splits.
SCENARIOS = {
    "train": ("收集意见 整理问题 拟定方案", "选题 采访 编辑 校对 出版", "检查库存 装箱 寄出",
              "建立分支 修改代码 运行测试 合并", "明确目标 分解任务 分配人手 跟进进度",
              "提出假设 设计实验 记录结果 分析数据"),
    "validation": ("预约会场 布置会场 引导入场", "选择路线 准备行李 出发 到达"),
}


def examples(split, seed=42):
    rng = random.Random(f"plan-v1/{seed}/{split}")
    for i, example in enumerate(SCENARIOS[split]):
        steps = example.split()
        order = steps.copy()
        rng.shuffle(order)
        edges = list(zip(steps, steps[1:]))
        rng.shuffle(edges)
        plan = Plan(tuple(order), tuple(edges))
        good = json.dumps({"顺序": steps}, ensure_ascii=False)
        bad = steps.copy()
        if i % 3 == 0:
            bad[0], bad[1] = bad[1], bad[0]
        elif i % 3 == 1:
            bad[-1] = bad[0]
        else:
            bad.pop()
        wrong = json.dumps({"顺序": bad}, ensure_ascii=False)
        issue = plan.check(wrong)
        if not issue or plan.check(good):
            raise ValueError("Invalid preference pair")
        group = f"plan-v1-{split}-{i}"
        for prompt in (plan.prompt(), revision_prompt(plan.prompt(), wrong, issue)):
            yield dict(group_id=group, messages=[dict(role="user", content=prompt),
                                                 dict(role="assistant", content=good)]), dict(
                group_id=group, prompt=prompt, chosen=good, rejected=wrong)


def write(out, seed):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"plans"
        dest.mkdir()
        for split in SCENARIOS:
            for kind, rows in zip(("sft", "dpo"), zip(*examples(split, seed)), strict=True):
                with (dest/f"{split}-{kind}.jsonl").open("x", encoding="utf8") as file:
                    for row in rows:
                        print(json.dumps(row, ensure_ascii=False), file=file)
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    write(args.out, args.seed)
