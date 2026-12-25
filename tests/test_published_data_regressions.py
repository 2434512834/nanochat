"""End-to-end regressions for the capability and MID data actually published."""
from collections import Counter, defaultdict
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.capability_tasks import UNKNOWN, write_dataset
from data.verifiable_tasks import load_split
from scripts.prepare_formal_data import prepare


@pytest.mark.parametrize("seed", [42, 713])
def test_published_facts_defeat_letter_and_position_shortcuts(tmp_path, seed):
    count = 128
    root = tmp_path/"tasks"
    write_dataset(root, train_count=count, dev_count=count, test_count=count, seed=seed)
    # Re-run the actual old rule on the serialized evaluation prompts.
    from experiments.cloud_validation_20261225.diagnose import baseline
    totals, wins = Counter(), Counter()
    for line in (root/"dev-eval.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        domain = case["domain"]
        if domain in {"memory_current", "memory_previous", "memory_other"} or domain.startswith("grounding_"):
            totals[domain] += 1
            wins[domain] += baseline(case["messages"]) == case["answer"]
    assert len(totals) == 6 and set(totals.values()) == {count}
    assert wins.total() < totals.total()/2, wins
    assert all(wins[k] < count for k in totals), wins

    for split in ("train", "dev", "test"):
        rows = load_split(root, split, for_training=split == "train")
        contrasts = defaultdict(dict)
        positions, letters = defaultdict(set), defaultdict(set)
        for row in rows:
            if not row["task"].startswith("grounding_"):
                continue
            question = row["messages"][0]["content"]
            target = re.search(r"([AGN]\d{6}[A-Z]) 当前使用", question)[1]
            pairs = re.findall(r"([AGN]\d{6}[A-Z]) 的代号为 ([AGN]\d{6}[UVZ]\d{2})", question)
            assert len(pairs) in (2, 3) and len(set(pairs)) == 2
            assert row["answer"] == dict(pairs).get(target, UNKNOWN)
            kind = row["task"].removeprefix("grounding_")
            contrasts[row["group_id"]][kind] = (target, pairs)
            if kind != "missing":
                letters[kind].add(row["answer"][-3])
                positions[kind].add(pairs[0][0] == target)
        assert len(contrasts) == count
        for kind in ("original", "revised"):
            assert letters[kind] == set("UVZ") and positions[kind] == {True, False}
        for group in contrasts.values():
            subject, old = group["original"]
            assert group["revised"][0] == group["missing"][0] == subject
            new, missing = group["revised"][1], group["missing"][1]
            # Alter only the subject's value or its presence. Keep the same
            # slots, number of mentions, candidate codes and distractor.
            assert subject in dict(old) and subject not in dict(missing)
            assert dict(old)[subject] != dict(new)[subject]
            for (name, code), (n, c), (absent, candidate) in zip(old, new, missing, strict=True):
                assert name == n and candidate == code
                if name == subject:
                    assert absent not in dict(old) and c != code
                else:
                    assert (absent, candidate) == (n, c) == (name, code)


def test_mid_publishes_last_complete_groups_after_validation_dedup(tmp_path):
    base, dialogue, kd, output = [tmp_path/n for n in ("base", "dialogue", "kd", "prepared")]
    base.mkdir()
    for i, split in enumerate(("train", "val")):
        (dialogue/split).mkdir(parents=True)
        pq.write_table(pa.table({"text": [split]}), base/f"{i}.parquet")
        pq.write_table(pa.table({"text": [split], "turns": [["a", "b"]]}), dialogue/split/"a.parquet")
    validation = [f"held-{i}" for i in range(64)]
    train = [f"train-{i}" for i in range(128)]
    for topic, start, end in (("film", 0, 31), ("music", 31, 63), ("travel", 63, 128)):
        folder = kd/topic
        folder.mkdir(parents=True)
        for split, docs in (("dev", validation[start:end]), ("train", [validation[0], *train[start:end]])):
            rows = [{"messages": [{"message": s}]} for s in docs]
            (folder/f"{split}.json").write_text(json.dumps(rows), encoding="utf-8")

    summary = prepare(output, base, dialogue, kd)
    for suffix, docs in (("", train), ("_val", validation)):
        filename = f"long{suffix}.jsonl"
        assert summary[filename] == len(docs)//64
        lines = (output/"mid"/filename).read_text(encoding="utf-8").splitlines()
        groups = [json.loads(line)["text"].split("\n\n") for line in lines]
        assert groups == [docs[i:i+64] for i in range(0, len(docs), 64)]
    # An existing, truncated output must never be accepted or overwritten.
    damaged = output/"mid"/"long.jsonl"
    truncated = damaged.read_bytes().splitlines(keepends=True)[0]
    damaged.write_bytes(truncated)
    with pytest.raises(ValueError, match="Existing mid-training data differ"):
        prepare(output, base, dialogue, kd)
    assert damaged.read_bytes() == truncated
