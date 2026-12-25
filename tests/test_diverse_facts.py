import json
import random
from collections import defaultdict

import pytest

from data.capability_audit import DOMAINS, decode, measure
from data.capability_tasks import FACT_PROTOCOL, SPLITS, UNKNOWN, generate_split, write_dataset
from data.verifiable_tasks import load_split
from eval.fixed_scoring import load_suite, scan_unseen_train_hashes, summarize_results


def test_first_match_shortcut_and_structural_holdout():
    original, varied = (measure(100, 42, d) for d in (False, True))
    assert original["first_verb_correct"] == original["first_verb_total"] == 200
    assert original["train_dev_overlap"]["renamed_graphs"] > 0
    assert varied["first_verb_correct"] < 60
    assert not any(varied["train_dev_overlap"].values())
    for domain, stats in varied["dev"].items():
        assert stats["total"] == stats["hops_1"] == 100
        assert not stats["special_marker"] and not stats["legacy_label_present"]
        if domain.startswith("grounding_") and domain != "grounding_missing":
            assert all(stats[f"slot_{i}"] >= 10 for i in range(3))


def test_all_split_bindings_and_counterfactual_changes():
    before = random.getstate()
    for depth, split in enumerate(SPLITS):
        _, cases = generate_split(split, 30, 16, diverse_facts=True)
        groups = defaultdict(dict)
        for case in cases:
            if case["domain"] not in DOMAINS:
                continue
            users, pairs, name, hops, answer = decode(case)
            assert hops == depth and answer == case["answer"]
            assert len({v for _, v in pairs}) == len(pairs)
            assert all(len(v) == 10 and v.isdigit() for _, v in pairs)
            if "contrast_id" in case:
                groups[case["contrast_id"]][case["domain"]] = (users[0], pairs, name, answer)
            else:
                assert len(pairs) == 6 and len({n for n, _ in pairs}) == 3
                assert sum(n == name for n, _ in pairs) == 2
        assert len(groups) == 30
        for group in groups.values():
            prompt, pairs, target, old = group["grounding_original"]
            revised, swapped, same, new = group["grounding_revised"]
            missing, absent, query, answer = group["grounding_missing"]
            assert target == same == query and old != new and answer == UNKNOWN
            assert len(prompt) == len(revised) == len(missing)
            assert set(dict(pairs)) == set(dict(swapped)) and target not in dict(absent)
            assert len(set(pairs) - set(swapped)) == 2
            assert len(set(pairs) - set(absent)) == 1
            assert sorted(dict(pairs).values()) == sorted(dict(swapped).values()) == sorted(dict(absent).values())
    assert before == random.getstate()


def test_dataset_reconstruction_and_v2_compatibility(tmp_path):
    old, varied = tmp_path / "old", tmp_path / "varied"
    settings = dict(train_count=6, dev_count=3, test_count=3, everyday=True, binding=True)
    assert "fact_protocol" not in write_dataset(old, **settings)
    manifest = write_dataset(varied, **settings, diverse_facts=True)
    assert manifest["fact_protocol"] == FACT_PROTOCOL
    for split in SPLITS:
        rows = load_split(varied, split, for_training=split == "train")
        def unrelated(records):
            return [r for r in records if not r["task"].startswith(("memory", "grounding"))]
        assert unrelated(rows) == unrelated(load_split(old, split))
    cases, _ = load_suite(varied / "dev-eval.jsonl", expected_sha256=manifest["evaluation"]["dev"]["sha256"])
    assert scan_unseen_train_hashes(cases, hash_file=varied / "train-hashes.txt")["exact_overlap_checked"]
    assert summarize_results(cases, {c["id"]: c["answer"] for c in cases})["overall"]["accuracy"] == 1.
    manifest["fact_protocol"] = "unknown"
    (varied / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fact_protocol"):
        load_split(varied, "train", for_training=True)
    with pytest.raises(ValueError, match="boolean"):
        generate_split("train", 1, 2, diverse_facts=1)
