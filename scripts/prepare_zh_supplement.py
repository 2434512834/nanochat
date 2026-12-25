"""Build a local synthetic candidate pack, independent of external downloads."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from filelock import FileLock

from data import capability_tasks as cap
from data import verifiable_tasks as ver
from eval.fixed_scoring import load_suite, scan_unseen_train_hashes
from nanochat.rewards import score
from nanochat.training_routes.admission import questions


EXPECTED = {"sft/train": 5400, "sft/dev": 380, "dpo/train": 1200, "dpo/dev": 80,
            "rlvr/train": 1950, "rlvr/dev": 150, "eval/dev": 400, "eval/test": 400}


def _preferences(rows):
    # Each binding group has two people and two phrasings. Swap the two real
    # answers, never fabricate a negative or use a reply from another example.
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    for group in groups.values():
        answers = Counter(row["answer"] for row in group)
        if sorted(answers.values()) != [2, 2]:
            raise ValueError("incomplete binding contrast")
        for row in group:
            user, assistant = row["messages"]
            gold = row["answer"]
            if assistant != {"role": "assistant", "content": gold} or user["role"] != "user":
                raise ValueError("invalid binding answer")
            other = next(answer for answer in answers if answer != gold)
            yield dict(prompt=user["content"], chosen=gold, rejected=other,
                       **{key: row[key] for key in ("task", "group_id", "sample_id", "split")})


def _verified(split, count, seed):
    for task in ver.TASKS:
        for row in ver.generate_split(split, task, count, seed):
            gold, prompt = row["answer"], row["prompt"]
            if (gold != ver.answer_for(task, row["operands"]) or row["messages"][-1]["content"] != gold
                    or score("exact", prompt, gold, gold, {}) != 1
                    or score("exact", prompt, gold + "X", gold, {}) != 0):
                raise ValueError("invalid verification label")
            # Native RLVR uses numeric difficulty. Preserve the source label separately.
            yield dict(row, verifier="exact", domain=task, source_difficulty=row["difficulty"],
                       difficulty=float(task == "add_3digit"))


def generate(seed):
    views = {}
    for split, sft_full, sft_extra, dpo_groups, eval_groups in (
        ("train", 200, 25, 150, 0), ("dev", 14, 2, 10, 12), ("test", 0, 0, 0, 12),
    ):
        # A complete generator index yields 26 conversations, including 8
        # binding examples, and 34 evaluation cases when expanding memory turns.
        sft_end = sft_full + sft_extra
        dpo_end = sft_end + dpo_groups
        rows, cases = cap.generate_split(split, dpo_end + eval_groups, seed, everyday=True,
                                         binding=True, varied_queries=True, diverse_facts=True)
        if split != "test":
            def bindings(start, end):
                return [r for r in rows[26*start:26*end] if r["task"].startswith("binding_")]
            views[f"sft/{split}"] = rows[:26*sft_full] + bindings(sft_full, sft_end)
            views[f"dpo/{split}"] = list(_preferences(bindings(sft_end, dpo_end)))
            views[f"rlvr/{split}"] = list(_verified(split, 650 if split == "train" else 50, seed))
        if eval_groups:
            # Keep all turns of the last episode and exclude its two complete
            # binding families. The independent reader verifies contrast groups.
            views[f"eval/{split}"] = cases[34*dpo_end:-8]
    return views


def _audit(views):
    if {k: len(v) for k, v in views.items()} != EXPECTED:
        raise ValueError("unexpected generator cardinality")
    owners, training = {}, set()
    for name, rows in views.items():
        for row in rows:
            if name.startswith("dpo/"):
                history = [{"role": "user", "content": row["prompt"]}]
            else:
                history = row["messages"]
            identities = [("user", key) for key in questions(history)]
            identities.append(("family", row["family_id"] if name.startswith("eval/") else row["group_id"]))
            for key in identities:
                if owners.setdefault(key, name) != name:
                    raise ValueError(f"cross-view overlap in {name}")
            if name.endswith("/train"):
                for i, message in enumerate(history):
                    if message["role"] == "user":
                        training.add(cap.digest(history[:i+1]))
    return sorted(training)


def publish(output, seed=20261225):
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0), tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        root = Path(tmp) / "supplement"
        views = generate(seed)
        training = _audit(views)
        manifest = dict(format="nanochat-zh-supplement-v1", seed=seed, synthetic=True,
                        generators=[cap.VERSION, cap.FACT_PROTOCOL, ver.VERSION], files={})
        for name, rows in views.items():
            rel = name + ".jsonl"
            file = root / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            raw = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                          for r in rows).encode()
            file.write_bytes(raw)
            manifest["files"][rel] = dict(rows=len(rows), sha256=sha256(raw).hexdigest(),
                                          tasks=dict(Counter(r.get("task", r.get("domain")) for r in rows)))
        hashes = root / "train-hashes.txt"
        hashes.write_bytes("".join(h + "\n" for h in training).encode("ascii"))
        manifest["train_hashes_sha256"] = sha256(hashes.read_bytes()).hexdigest()
        for split in ("dev", "test"):
            rel = f"eval/{split}.jsonl"
            suite, _ = load_suite(root / rel, expected_sha256=manifest["files"][rel]["sha256"])
            scan_unseen_train_hashes(suite, hash_file=hashes)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
        root.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    result = publish(args.output, args.seed)
    print(json.dumps({k: v["rows"] for k, v in result["files"].items()}))
