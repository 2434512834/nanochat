"""Chinese paired queries. Development/test pairs and all counterfactuals stay together."""
import json
from pathlib import Path
import random


def examples(split, count, seed=81345):
    if not 1 <= count <= (2000 if split == "train" else 1000):
        raise ValueError("Group count exceeds supported range")
    rng = random.Random(seed + ("train", "dev", "test").index(split))
    names = "ABCDEFGH"
    # Assign every unordered pair once. Keep all eight names visible in training.
    pairs = [(a, b) for i, a in enumerate(names) for j, b in enumerate(names)
             if i < j and {1: "test", 2: "dev"}.get(min(j-i, i+8-j), "train") == split]
    seen = set()
    for i in range(count):
        kind = ("lookup", "interference", "update", "missing")[i % 4]
        while True:
            a, b = rng.sample(rng.choice(pairs), 2)
            u, v, w = rng.sample("0123456789", 3)
            key = kind, a, b, u, v, w if kind in ("interference", "update") else None
            if key not in seen:
                seen.add(key)
                break
        items = [(a, u), (b, v)]
        if kind == "interference":
            items.insert(rng.randrange(3), ("Z", w))
        if kind == "update":
            items.append((a, w))
        queries = (a, b) if kind != "missing" else (a, "Z")
        for variant in ("regular", "paraphrase") if split == "test" else ("regular",):
            for name in queries:
                text = "编号记录：" if variant == "regular" else "下面是登记簿："
                locations, links = {}, []
                for entity, value in items:
                    pos = len(text)
                    text += f"{entity}={value}；"
                    locations[entity] = (value, pos+2)
                    links.append(dict(kind="entity", query=pos+2, start=pos, end=pos+1))
                text += ("取最新编号，查不到写?。查询：" if variant == "regular"
                         else "没有就填?，有就只填最后登记的数字。对象：")
                query = len(text)
                text += name
                answer = "?"
                if name in locations:
                    answer, pos = locations[name]
                    links.extend([dict(kind="entity", query=None, start=query, end=query+1),
                                  dict(kind="answer", query=None, start=pos, end=pos+1)])
                yield dict(group=f"{split}-{i}-{variant}", task=f"{kind}/{variant}",
                           prompt=text, answer=answer, links=links)


def make_dataset(directory: Path, train_groups=1200, eval_groups=128):
    if not 4 <= train_groups <= 2000 or not 4 <= eval_groups <= 1000:
        raise ValueError("Expected 4..2000 train and 4..1000 evaluation groups")
    directory.mkdir(parents=True, exist_ok=False)
    for split in ("train", "dev", "test"):
        with (directory / f"{split}.jsonl").open("x", encoding="utf8") as file:
            for row in examples(split, train_groups if split == "train" else eval_groups):
                print(json.dumps(row, ensure_ascii=False), file=file)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make_dataset(parser.parse_args().directory)
