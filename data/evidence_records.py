"""Held-out Chinese staff records with disjoint people, multi-byte names and digit strings."""
from pathlib import Path
import argparse
import json
import random


def records(split, groups, seed=21437):
    pool = {"train": "郑许蒋田何顾高沈罗唐范卢", "dev": "彭段钱乔", "test": "陆贺杜邹"}[split]
    names = [a+b for a in pool for b in "安平新燕欣文春宁叶慧"]
    rng = random.Random(f"{seed}:{split}")
    for group in range(groups):
        task = ("lookup", "revision", "unknown", "lookup")[group % 4]
        people = rng.sample(names, 4)
        codes = [f"{n:04}" for n in rng.sample(range(10000), 4)]
        facts = list(zip(people[:3], codes[:3]))
        rng.shuffle(facts)
        if task == "revision":
            facts.append((people[0], codes[3]))
        intro, verb, request = rng.choice([
            ("人员名册。", "的工号是", "请告诉我{}的工号。"),
            ("请核查记录。", "，工号", "查一下{}的工号。"),
            ("当日登记。", "对应号码", "{}现在用哪个号码？"),
        ]) if split != "test" or group % 4 != 3 else (
            "最新的工作证清单。", "持有证号", "员工{}的证号是多少？")
        text = intro
        sources, links = {}, []
        for j, (person, code) in enumerate(facts):
            if j == 3:
                text += "变更："
            start = len(text)
            text += person + verb
            pos = len(text)
            text += code + "。"
            sources[person] = (code, pos)
            links.append(dict(kind="entity", start=start, end=start+len(person), query=pos))
        for person in (people[0], people[3] if task == "unknown" else people[1]):
            sentence = request.format(person)
            query = len(text) + sentence.index(person)
            prompt = text + sentence + "只写最新的四位数字；缺少记录写未知。"
            evidence = links.copy()
            answer = "未知"
            if person in sources:
                answer, pos = sources[person]
                evidence.extend([dict(kind="entity", start=query, end=query+len(person), query=None),
                                 dict(kind="answer", start=pos, end=pos+len(answer), query=None)])
            yield dict(prompt=prompt, answer=answer, links=evidence, group=f"{split}-{group}",
                       task="new_wording" if split == "test" and group % 4 == 3 else task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--train-groups", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=21437)
    args = parser.parse_args()
    if args.train_groups < 4:
        parser.error("Require at least four training groups")
    args.directory.mkdir(exist_ok=False, parents=True)
    for split, groups in (("train", args.train_groups), ("dev", 64), ("test", 128)):
        with (args.directory/f"{split}.jsonl").open("x", encoding="utf8") as f:
            for row in records(split, groups, args.seed):
                print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
