"""Generate deterministic, disjoint pilot tasks for verified repair and agent RLVR."""
import argparse
import json
from pathlib import Path
from random import Random


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def tasks(index):
    rng = Random(index)
    a, b, c = rng.sample(range(2, 30), 3)
    def row(domain, prompt, gold, verifier, **env):
        return dict(domain=domain, prompt=f"任务 {index}。{prompt}", answer=encode(gold),
                    verifier=verifier, environment=env, difficulty=.8, group_id=f"{domain}-{index}")

    depth = 4 + index % 5
    inputs = [index + 2] + [rng.randrange(2, 10) for _ in range(depth)]
    operations, answers, instructions = [], [], []
    value = inputs[0]
    for i, operand in enumerate(inputs[1:]):
        op = rng.choice("+-*")
        operations.append([len(inputs)+i-1 if i else 0, op, i+1])
        value = {"+":value+operand, "-":value-operand, "*":value*operand}[op]
        answers.append(value)
        instructions.append(f"{op}{operand}")
    yield row("math", f"从 {inputs[0]} 开始严格从左到右依次执行 {'，'.join(instructions)}。"
              '输出 JSON，steps 为每一步的结果数组，unit 为空字符串。',
              dict(steps=answers, unit=""), "calculation", inputs=inputs, operations=operations, unit="")
    yield row("science", f"质量 {a} kg 的物体只受同方向的两个力 {b*a} N 和 {c*a} N，"
              f"从静止开始运动 {b} s。按合力、加速度、末速度的顺序返回 SI 数值。"
              "输出 JSON，steps 为结果数组，unit 为末速度单位 m/s。",
              dict(steps=[a*(b+c), b+c, (b+c)*b], unit="m/s"), "calculation",
              inputs=[a,b*a,c*a,b], operations=[[1,"+",2],[4,"/",0],[5,"*",3]], unit="m/s")
    names = list("ABCDEFG"[:4+index%4])
    rng.shuffle(names)
    constraints = [[x,"lt",y] for x,y in zip(names,names[1:])]
    rng.shuffle(constraints)
    yield row("logic", "把每个字母分配到从 1 开始的不同名次。按以下约束输出字母到名次的 JSON 对象。"
              + "，".join(x+"<"+y for x,_,y in constraints),
              {k:i+1 for i,k in enumerate(names)}, "logic",
              domains={k:list(range(1,len(names)+1)) for k in names}, constraints=constraints)
    sources = {"A":f"订单 {index} 使用批号 X{a}。", "B":f"批号 X{b} 的数量为 {c}。"}
    supported = Random(f"evidence-{index//2}").randrange(2) == index % 2
    if supported:
        sources["C"] = f"批号 X{a} 的数量为 {b}。"
    answer = dict(answer=b if supported else None, citations=["A","C"] if supported else [])
    yield row("evidence", f"材料 {encode(sources)}。订单 {index} 的数量是多少？"
              '输出 JSON，answer 为整数，citations 为全部依据编号。证据不足返回 {"answer":null,"citations":[]}。',
              answer, "evidence", sources=sources, **answer)


def project(index):
    bias, scale = index+2, 2+index%5
    files = {"src/adjust.py":"def adjust(x): return x - 1",
             "src/scale.py":"def scale(x): return x + 1",
             "spec.txt":f"adjust 必须加 {bias}，scale 必须乘 {scale}。"}
    def suite(inputs):
        return dict(pipeline=[["src/adjust.py","adjust"],["src/scale.py","scale"]],
                    tests=[dict(input=x, expected=(x+bias)*scale) for x in inputs])
    actions = [dict(tool="read",path="spec.txt"),dict(tool="project_test"),
               dict(tool="edit",path="src/adjust.py",old="x - 1",new=f"x + {bias}"),
               dict(tool="edit",path="src/scale.py",old="x + 1",new=f"x * {scale}"),
               dict(tool="project_test"),dict(tool="finish")]
    goal = dict(project=suite([-bias, -1, 18]), required=["read","edit","project_test"],
                tests={f"src/{name}.py":dict(function=name,tests=[dict(args=[5],expected=y)])
                       for name,y in [("adjust",5+bias),("scale",5*scale)]})
    env = dict(interactive=True, max_steps=16, files=files, tools=["list","read","edit","project_test"],
               public_tests={"project":suite([3])}, goal=goal)
    return dict(prompt=f"修复工程 {index}。读取 spec.txt，修复 src/adjust.py 和 src/scale.py，"
                '先执行 adjust 再执行 scale。每轮一个 JSON 动作，tool 可选 list、read(path)、'
                'edit(path,old,new)、project_test、finish。运行测试并修正后提交。',
                answer=encode(actions), verifier="agent", environment=env, difficulty=.9)


def repository_project(index):
    """Run the public integration test, then verify outputs in a fresh sandbox."""
    row = project(index)
    env = row["environment"]
    files = env["files"]
    cases = env.pop("public_tests")["project"]["tests"]
    hidden = env["goal"].pop("project")["tests"]
    files["Makefile"] = "test:\n\tpython3 public.py\n"
    files["pipeline.py"] = ("from src.adjust import adjust\nfrom src.scale import scale\n"
                            "def run(x): return scale(adjust(x))\n")
    files["public.py"] = "from pipeline import run\n" + "".join(
        f"assert run({case['input']}) == {case['expected']}\n" for case in cases)
    env["editable"] = ["src/adjust.py", "src/scale.py"]
    env["build"] = dict(argv=["make","test"])
    env["goal"]["build"] = dict(
        argv=["python3","-B","-c", "from pipeline import run; print(*map(run, "
              + repr([x["input"] for x in hidden]) + "))"],
        expected=" ".join(str(x["expected"]) for x in hidden))
    for values in (env["tools"], env["goal"]["required"]):
        values[values.index("project_test")] = "repo_test"
    for key in ("prompt", "answer"):
        row[key] = row[key].replace("project_test", "repo_test")
    return row


def generate(root, count):
    if not 2 <= count <= 10**7:
        raise ValueError("Use between 2 and 10 million groups per split")
    root.mkdir(parents=True, exist_ok=False)
    for i, split in enumerate(("train","validation","dev","test","calibration")):
        indices = [10*(j//2) + 2*i + j%2 for j in range(count)]
        with (root/f"{split}.jsonl").open("x", encoding="utf8") as out:
            for index in indices:
                for row in tasks(index):
                    print(encode(row), file=out)
        if i < 2:
            with (root/f"project-{split}.jsonl").open("x", encoding="utf8") as out:
                for index in indices:
                    print(encode(repository_project(index) if index % 2 == 0 else project(index)), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, default=32)
    args = parser.parse_args()
    generate(args.output, args.groups)
