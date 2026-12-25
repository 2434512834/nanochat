"""Regression cases for the v2 fact generator, grouping, coverage and reward audit."""
import json
import random
import re
from collections import Counter

import pytest

from data.capability_tasks import generate_split, UNKNOWN, VERSION
from nanochat.local_recipe import check_coverage
from nanochat.training_routes.pipeline_audit import audit_stage_splits
from scripts.prepare_formal_data import mid_rows


def test_fact_roles_are_not_code_letters_or_slots():
    state = random.getstate()
    rows, cases = generate_split("dev", 600, 42)
    assert VERSION == "capability-tasks-v2" and random.getstate() == state
    assert (rows, cases) == generate_split("dev", 600, 42)
    letters, positions, sizes = Counter(), Counter(), set()
    for case in cases:
        domain = case["domain"]
        users = [m["content"] for m in case["messages"] if m["role"] == "user"]
        question = users[-1]
        if domain in ("memory_current", "memory_previous", "memory_other"):
            name = re.search(r"G\d{6}[A-Z]", question)[0]
            facts = [re.search(r"G\d{6}[UVZ]\d{2}", line)[0] for line in users[:3] if name in line]
            assert len(facts) == (1 if domain == "memory_other" else 2)
            assert case["answer"] == facts[0 if domain == "memory_previous" else -1]
            letters[domain, case["answer"][-3]] += 1
            positions[domain, case["turn_index"]] += 1
        if domain.startswith("grounding_"):
            name = re.search(r"(G\d{6}[A-Z]) 当前", question)[1]
            facts = re.findall(r"(G\d{6}[A-Z]) 的代号为 (G\d{6}[UVZ]\d{2})", question)
            sizes.add(len(facts))
            assert len(dict(facts)) == 2
            assert dict(facts).get(name, UNKNOWN) == case["answer"]
            assert (name in dict(facts)) == (domain != "grounding_missing")
    assert sizes == {2, 3}
    assert len(letters) == len(positions) == 9
    assert all(140 < n < 260 for n in (*letters.values(), *positions.values()))


@pytest.mark.parametrize("size", [0, 1, 63, 64, 65, 127, 128, 129, 192])
def test_mid_groups_after_dedup(tmp_path, size):
    docs = [str(i) for i in range(size)]
    for label, values in zip(("film", "music", "travel"), (docs[:32], docs[31:64], docs[64:])):
        folder = tmp_path/label
        folder.mkdir()
        rows = [dict(messages=[dict(message=v)]) for v in ["seen", "", *values]]
        (folder/"dev.json").write_text(json.dumps(rows))
    seen = {"seen"}
    result = list(mid_rows(tmp_path, True, seen))
    assert [s for k, s in result if k == "knowledge"] == docs
    groups = [s.split("\n\n") for k, s in result if k == "long"]
    assert len(groups) == size // 64 and all(len(g) == 64 for g in groups)
    assert [s for g in groups for s in g] == docs[:size//64*64]


def test_coverage_checks_actual_selection():
    pool = [dict(source_id="a", sample_id=i, document_id=i//2, task=str(i%2), supervised=i+1)
            for i in range(4)]
    limits = dict(min_sample_fraction=.75, min_document_fraction=1.,
                  supervised_shares={"0": .4, "1": .6}, max_share_error=0.)
    spec = dict(field="task", weights={"0": 1, "1": 1}, coverage=limits)
    assert check_coverage(pool, pool, spec)["supervised"] == {"0": 4, "1": 6}
    with pytest.raises(ValueError, match="sample coverage"):
        check_coverage(pool, pool[:2]*2, spec)
    limits["min_sample_fraction"] = .5
    with pytest.raises(ValueError, match="document coverage"):
        check_coverage(pool, pool[:2]*2, spec)
    with pytest.raises(ValueError, match="share error"):
        check_coverage(pool, pool[:-1], spec)
    del pool[0]["document_id"]
    with pytest.raises(ValueError, match="document_id"):
        check_coverage(pool, pool, spec)


def test_reward_cluster_and_wording_holdout(tmp_path):
    train, dev = tmp_path/"train", tmp_path/"dev"
    stage = dict(name="reward", mode="dpo", kind="outcome",
                 args=["--train", str(train), "--validation", str(dev)])
    dev.write_text(json.dumps(dict(prompt="三加五是多少？", semantic_cluster="sum-3-5")))
    for row in (dict(prompt="请问，三加五是多少?"), dict(prompt="求 3+5", semantic_cluster="sum-3-5")):
        train.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="leakage"):
            audit_stage_splits([stage])
    train.write_text(json.dumps(dict(prompt="三减五是多少？")))
    audit_stage_splits([stage])
    with pytest.raises(ValueError, match="leakage"):
        audit_stage_splits([stage], [dict(messages="请问三加五是多少")])


def test_coverage_bound_to_real_plan_and_replay(tmp_path):
    from nanochat.local_recipe import build, replay
    from test_checkpoint_manager import make_tokenizer

    tok = make_tokenizer()
    for split in ("train", "dev"):
        rows = [dict(document_id=i//2, task=str(i%2), messages=[
            dict(role="user", content=f"{split}-{i}"), dict(role="assistant", content="yes")])
            for i in range(6)]
        (tmp_path/f"{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    shares = {"0": .5, "1": .5}
    spec = dict(seed=123, samples=6, field="task", weights=shares,
                sources=[dict(id="local", path=str(tmp_path), kind="jsonl")],
                coverage=dict(min_sample_fraction=1, min_document_fraction=1,
                              supervised_shares=shares, max_share_error=0))
    plan, train, dev = build(spec, tok, 128)
    assert plan["coverage"]["document"]["used"] == 3
    assert plan["coverage"]["sample"]["used"] == 6
    assert replay(json.loads(json.dumps(plan)), tok, 128) == (train, dev)
    plan["coverage"]["document"]["used"] = 2
    with pytest.raises(ValueError, match="changed"):
        replay(plan, tok, 128)
    with pytest.raises(ValueError, match="sample coverage"):
        build(dict(spec, samples=4), tok, 128)


def test_paired_suite_protects_answerable_and_missing():
    from experiments.facts_ablation import corpus, encoded
    from test_checkpoint_manager import make_tokenizer

    tok = make_tokenizer()
    train, _, dev = corpus(tok, 42, contrasts=True)
    blocked = {tuple(encoded(tok, q, a)[0]) for _, _, q, a in dev}
    assert not any(tuple(prompt) in blocked for group in train for prompt, _ in group)
    matched = [(task, q, a) for task, _, q, a in dev if task.startswith("matched_")]
    assert len(matched) == 4*32
    assert all(q.endswith("无则答无") and (a == "无") == (task == "matched_missing")
               for task, q, a in matched)
