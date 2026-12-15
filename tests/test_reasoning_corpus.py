from copy import deepcopy
import hashlib
import json

import pytest

from data.reasoning_corpus import (_validate_episode_rows, generate_splits, load_manifest, load_split,
                                  teacher_completion, write_corpus)
from nanochat.reasoning.verifier import score_completion


def test_reasoning_publication_is_deterministic_and_sealed(tmp_path):
    train_root, first_test_root = tmp_path / "training", tmp_path / "sealed"
    other_train, other_test = tmp_path / "other-training", tmp_path / "other-sealed"
    recipe = dict(train_count=44, dev_count=16, test_count=24, seed=302)
    first = write_corpus(train_root, first_test_root, **recipe)
    second = write_corpus(other_train, other_test, **recipe)
    assert first == second
    assert first["development"]["publication_id"] == first["sealed_test"]["publication_id"]
    assert first["development"]["split_sha256"] == first["sealed_test"]["split_sha256"]
    assert sorted(path.name for path in train_root.iterdir()) == ["dev.jsonl", "manifest.json", "train.jsonl"]
    assert sorted(path.name for path in first_test_root.iterdir()) == ["manifest.json", "test.jsonl"]
    assert {name: (train_root / name).read_bytes() for name in ("train.jsonl", "dev.jsonl", "manifest.json")} == {
        name: (other_train / name).read_bytes() for name in ("train.jsonl", "dev.jsonl", "manifest.json")}
    assert (first_test_root / "test.jsonl").read_bytes() == (other_test / "test.jsonl").read_bytes()
    train, dev, test = (load_split(root, split) for root, split in
                        ((train_root, "train"), (train_root, "dev"), (first_test_root, "test")))
    assert [len(train), len(dev), len(test)] == [44, 16, 24]
    assert len({row["group_id"] for row in train + dev + test}) == 83
    assert first["sealed_test"]["files"]["test"]["episodes"] == 1
    assert {"chat", "direct", "steps"} <= {row["output_mode"] for row in train}
    training_graphs = {row["graph_signature"] for row in train + dev}
    training_families = {row["template_family"] for row in train + dev}
    assert {row["graph_signature"] for row in test if row["slice"] == "new_operation_graph"} - training_graphs
    assert {row["template_family"] for row in test if row["slice"] == "new_wording"}.isdisjoint(training_families)
    with pytest.raises(ValueError, match="not available"):
        load_split(train_root, "test")
    with pytest.raises(ValueError, match="not available"):
        load_split(first_test_root, "train")
    with pytest.raises(FileExistsError):
        write_corpus(train_root, tmp_path / "unused", **recipe)


def test_sealed_multiturn_episode_binds_complete_prior_answers(tmp_path):
    development, sealed = tmp_path / "training", tmp_path / "sealed"
    write_corpus(development, sealed, train_count=12, dev_count=8, test_count=12)
    test = load_split(sealed, "test")
    first, followup = [row for row in test if row.get("episode_id")]
    assert first["episode_id"] == followup["episode_id"]
    assert (first["turn_index"], followup["turn_index"]) == (0, 1)
    assert (first["output_mode"], followup["output_mode"]) == ("direct", "steps")
    assert first["group_id"] == followup["group_id"]
    assert first["facts"] == followup["facts"] and first["answer"] == followup["answer"]
    assert followup["messages"][:-2] == first["messages"]
    assert followup["answer"] not in followup["messages"][-2]["content"]
    assert score_completion(followup, teacher_completion(followup))["reason_code"] == "ok"

    altered = deepcopy(followup)
    altered["messages"][1]["content"][0]["text"] = "错误的上轮答案"
    with pytest.raises(ValueError, match="gold history"):
        _validate_episode_rows([first, altered])
    with pytest.raises(ValueError, match="indices"):
        _validate_episode_rows([followup, first])
    with pytest.raises(ValueError, match="noncontiguous"):
        _validate_episode_rows([first, test[0], followup])


def test_bound_loader_refuses_modified_bytes_without_touching_the_other_bundle(tmp_path):
    train_root, sealed_root = tmp_path / "training", tmp_path / "sealed"
    write_corpus(train_root, sealed_root, train_count=8, dev_count=8, test_count=8)
    manifest_bytes = (train_root / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert load_manifest(train_root, expected_sha256=manifest_sha)["bundle"] == "development"
    with pytest.raises(ValueError, match="manifest hash"):
        load_manifest(train_root, expected_sha256="0" * 64)
    (sealed_root / "test.jsonl").write_bytes(b"altered\n")
    assert len(load_split(train_root, "train", expected_manifest_sha256=manifest_sha)) == 8
    with pytest.raises(ValueError, match="split hash"):
        load_split(sealed_root, "test")

    # Editing the local file record leaves it incompatible with the common
    # commitment. Editing that commitment changes its publication identity.
    manifest_path = sealed_root / "manifest.json"
    changed_hash = hashlib.sha256(b"altered\n").hexdigest()
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"]["test"]["sha256"] = changed_hash
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="split record"):
        load_split(sealed_root, "test")
    manifest["split_sha256"]["test"] = changed_hash
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="publication commitment"):
        load_split(sealed_root, "test")


def _purchase_row():
    rows = generate_splits(train_count=24, dev_count=16, test_count=24, seed=302)["train"]
    return next(row for row in rows if row["task"] == "purchase_total" and row["output_mode"] == "steps")


def test_verifier_recomputes_results_instead_of_trusting_matching_final_answer():
    sample = _purchase_row()
    completion = teacher_completion(sample)
    assert score_completion(sample, completion)["reason_code"] == "ok"
    reason_text = next(part["text"] for part in sample["messages"][-1]["content"] if part["type"] == "reasoning")
    first_line = reason_text.splitlines()[0]
    modified = json.loads(first_line)
    modified["result"] += 1
    scored = score_completion(sample, completion.replace(first_line, json.dumps(modified), 1))
    assert scored["final_answer_correct"]
    assert scored["process_status"] == "incorrect"
    assert scored["reason_code"] == "wrong_step_result"
    modified["inputs"] = ["step:s2", "fact:first_quantity"]
    scored = score_completion(sample, completion.replace(first_line, json.dumps(modified), 1))
    assert scored["dependency_status"] == "incorrect"


def test_verifier_accepts_a_different_grounded_purchase_derivation():
    case = _purchase_row()
    facts = case["facts"]
    first = facts["first_quantity"] * facts["unit_price"]
    second = facts["second_quantity"] * facts["unit_price"]
    alternate = [("mul", ["fact:first_quantity", "fact:unit_price"], first),
                 ("mul", ["fact:second_quantity", "fact:unit_price"], second),
                 ("add", ["step:s1", "step:s2"], first + second),
                 ("sub", ["step:s3", "fact:discount"], first + second - facts["discount"])]
    trace = "\n".join(json.dumps({"id": f"s{index}", "op": op, "inputs": inputs, "result": result})
                      for index, (op, inputs, result) in enumerate(alternate, 1))
    completion = f"【推导】\n{trace}\n【答案】\n{case['answer']}"
    assert score_completion(case, completion)["reason_code"] == "ok"
    fake_check = f"【校验】\n{{\"ref\":\"step:s1\",\"value\":{first}}}\n【答案】"
    score = score_completion(case, completion.replace("【答案】", fake_check))
    assert score["final_answer_correct"] and score["process_status"] == "correct"
    assert score["verification_status"] == "incorrect"

    orphan = json.dumps({"id": "s9", "op": "add", "inputs": ["fact:first_quantity", "fact:second_quantity"],
                         "result": facts["first_quantity"] + facts["second_quantity"]})
    score = score_completion(case, completion.replace("【推导】\n", f"【推导】\n{orphan}\n"))
    assert score["final_answer_correct"] and score["dependency_status"] == "incorrect"


def test_verifier_requires_identifying_the_draft_error_and_rejects_loose_numeric_scoring():
    rows = generate_splits(train_count=30, dev_count=16, test_count=24, seed=302)["train"]
    correction = next(row for row in rows if row["task"] == "correction")
    complete = teacher_completion(correction)
    score = score_completion(correction, complete)
    assert score["final_answer_correct"] and score["reason_code"] == "ok"
    missing_diagnosis = "\n".join(line for line in complete.splitlines() if "first_error" not in line)
    score = score_completion(correction, missing_diagnosis)
    assert score["final_answer_correct"] and score["process_status"] == "incorrect"
    direct = next(row for row in rows if row["output_mode"] == "direct")
    assert score_completion(direct, direct["answer"])["reason_code"] == "ok"
    assert score_completion(direct, "错误推导，末尾数字碰巧为 " + direct["answer"])["final_answer_correct"] is False
