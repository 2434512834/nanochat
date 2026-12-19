"""Build independent pilot data for cold start and multi-domain joint RLVR."""
import argparse
from pathlib import Path

from scripts.reasoning_curriculum import tasks, encode


def demonstrations(i):
    x, y = i + 7, 2 + i % 7
    examples = {
        "decompose": (f"{y} 箱每箱 {x} 件，卖掉 {i} 件。分两行给出总数和余数。", [x*y,x*y-i]),
        "calculate": (f"先把 {x} 加 {y}，再平方。分两行给出和、平方。", [x+y,(x+y)**2]),
        "check": (f"库存 {x}，必须保留 {y} 件。能发出 {x-y+1} 件吗？先写最多可发数，再写是或否。", [x-y,"否"]),
        "verify": (f"核实 {x} 乘 {y} 等于 {x*y+i%2}。先写乘积，再写正确或错误。", [x*y,"错误" if i%2 else "正确"]),
        "plan": (f"A 耗时 {x} 分钟，B 耗时 {y} 分钟，B 必须先于 A。先写顺序，再写总时长。", ["B,A",x+y]),
        "correct": (f"草稿把 {x} 减去 {y} 算成 {x+y}。先写正确结果，再写草稿多算了多少。", [x-y,2*y]),
        "budget": (f"预算 {x}，每次消耗 {y}，先写最多执行次数，再写剩余预算。", list(divmod(x,y))),
        "direct": (f"只返回整数，{x} 的下一位整数是多少？", [x+1]),
    }
    for skill,(prompt,values) in examples.items():
        lines = list(map(str,values))
        text = "\n".join(lines)
        yield dict(prompt=prompt, response=text, answer=text, teacher="verified-arithmetic",
                   skill=skill, budget=32 if skill=="direct" else 96, verifier="process",
                   environment=dict(steps=[[v] for v in lines]), group_id=f"cold-{i}-{skill}")


def generate(root, groups):
    if not 2 <= groups <= 100000:
        raise ValueError("Use 2 to 100000 groups")
    root.mkdir(parents=True, exist_ok=False)
    from contextlib import ExitStack
    with ExitStack() as stack:
        streams = {k:stack.enter_context((root/(k+".jsonl")).open("x", encoding="utf8"))
                   for k in ("cold-train","cold-validation","math","science","logic","evidence","validation")}
        for j in range(groups + max(2,groups//4)):
            dev = j >= groups
            i = (j-groups+200000) if dev else j
            for row in demonstrations(i):
                print(encode(row), file=streams["cold-validation" if dev else "cold-train"])
            for row in tasks(1000000+i):
                env = row["environment"]
                if row["domain"] == "math":
                    row["difficulty"] = len(env["operations"])/9
                elif row["domain"] == "logic":
                    row["difficulty"] = (len(env["domains"])-3)/4
                elif row["domain"] == "evidence":
                    row["difficulty"] = .7 if env["citations"] else .3
                print(encode(row), file=streams["validation" if dev else row["domain"]])
    for split, start, count in (("train", 3000000, groups), ("validation", 4000000, max(2, groups//4))):
        with (root/f"index-{split}.jsonl").open("x", encoding="utf8") as stream:
            for i in range(start, start + count):
                parts = [r["prompt"]+"\n"+r["answer"] for j in range(3) for r in tasks(i*3+j)]
                print(encode(dict(text="\n".join(parts))), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--groups", type=int, default=32)
    args = parser.parse_args()
    generate(args.root, args.groups)
