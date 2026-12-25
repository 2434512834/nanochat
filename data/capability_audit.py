"""Offline rule probes for the synthetic fact generator. Never read the sealed split."""
import argparse
import json
import re
from collections import Counter, defaultdict

from .capability_tasks import FACT_PROTOCOL, UNKNOWN, VERSION, generate_split

DOMAINS = {"memory_current", "memory_previous", "memory_other", "grounding_original",
           "grounding_revised", "grounding_missing"}
CODE = re.compile(r"[AG]\d{6}[UVZ]\d{2}|\d{10}")
NAME = re.compile(r"[AG]\d{6}[A-Z](?!\d)|[A-Z]{8}")


def decode(case):
    """Resolve facts directly from user text, independent of generator state."""
    users = [m["content"] for m in case["messages"] if m["role"] == "user"]
    memory = case["domain"].startswith("memory_")
    if memory:
        lines = [line for line in users[:-1] if CODE.search(line)]
        pairs = [(NAME.search(line)[0], CODE.search(line)[0]) for line in lines]
    else:
        pairs = re.findall(f"({NAME.pattern}) 的代号为 ({CODE.pattern})", users[0])
    links = dict(re.findall(r"([A-Z]{8})指向([A-Z]{8})", users[-1]))
    name = NAME.findall(users[-1])[-1]
    hops = 0
    while name in links:
        name = links[name]
        hops += 1
        if hops > 2:
            raise ValueError("Ambiguous alias chain")
    values = [v for n, v in pairs if n == name]
    answer = values[0 if "更新前" in users[-1] else -1] if values else UNKNOWN
    return users, pairs, name, hops, answer


def measure(count=1000, seed=42, diverse=False):
    shapes, identifiers, prompts = {}, {}, {}
    by_domain = defaultdict(Counter)
    for split in ("train", "dev"):
        shapes[split], identifiers[split], prompts[split] = set(), set(), set()
        _, cases = generate_split(split, count, seed, diverse_facts=diverse)
        for case in cases:
            domain = case["domain"]
            if domain not in DOMAINS:
                continue
            users, pairs, target, hops, answer = decode(case)
            if answer != case["answer"]:
                raise ValueError(f"Incorrect synthetic label at {case['id']}")
            identifiers[split].update(item for pair in pairs for item in pair)
            prompts[split].add(case["source_hashes"][0])
            # Canonicalize the binding graph under entity/code renaming.
            labels = {}
            shape = tuple((labels.setdefault(n, len(labels)), labels.setdefault(v, len(labels))) for n, v in pairs)
            shapes[split].add((domain, hops, shape, labels.get(target)))
            if split != "dev":
                continue
            stats = by_domain[domain]
            candidates = [v for _, v in pairs]
            stats["total"] += 1
            stats["special_marker"] += any("<|" in line or "|>" in line for line in users)
            stats[f"hops_{hops}"] += 1
            stats[f"chars_{len(''.join(users))}"] += 1
            stats["always_unknown"] += answer == UNKNOWN
            if answer != UNKNOWN:
                stats["first"] += answer == candidates[0]
                stats["last"] += answer == candidates[-1]
                stats["lexicographic_max"] += answer == max(candidates)
                stats["max_numeric_suffix"] += answer == max(candidates, key=lambda c: int(c[-2:]))
                stats["first_entity_sorted"] += answer == min(pairs)[1]
                stats[f"slot_{candidates.index(answer)}"] += 1
                stats["legacy_label_present"] += answer[-3] in "UVZ"
            if domain in {"memory_current", "memory_other"}:
                # Exact same baseline attack, including first match semantics.
                verb = "更新" if domain == "memory_current" else "登记"
                stats["first_verb"] += answer in next(s for s in users if s.startswith(verb))
    return dict(protocol=FACT_PROTOCOL if diverse else VERSION, seed=seed, groups=count,
                kind="rule_only", dev=by_domain,
                first_verb_correct=sum(v.get("first_verb", 0) for v in by_domain.values()),
                first_verb_total=2 * count,
                train_dev_overlap=dict(exact=len(prompts["train"] & prompts["dev"]),
                                       facts=len(identifiers["train"] & identifiers["dev"]),
                                       renamed_graphs=len(shapes["train"] & shapes["dev"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps([measure(args.count, args.seed, d) for d in (False, True)], indent=2, sort_keys=True))
