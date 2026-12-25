import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from eval import strict, strict_evidence as evidence, strict_run
from eval.fixed_scoring import sha256_file
from nanochat.training_routes.admission import prompt_key


TOKENIZER = "c" * 64


def bundle(tmp_path, metric, *, split="dev", selection="selected", positive=False):
    root = tmp_path / "A"
    root.mkdir(exist_ok=True)
    dataset = tmp_path / (metric + ".jsonl")
    path = root / (metric + ".receipts.json")
    rows = [dict(prompt=f"{split} {metric} {i}", task=task, answers=[answer], key=i,
                 instruction_id_list=["case"], kwargs=[{}])
            for i, (task, answer) in enumerate([("passage_retrieval_zh", "段落12"),
                                                 ("passage_count", "7")])]
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = [prompt_key(r["prompt"]).hex() for r in rows]
    binding = dict(checkpoint_id="A", split=split)
    if split == "final":
        binding["selection_id"] = selection
    items = []
    for key, response in zip(ids, ["12 4 12", "7"], strict=True):
        item = dict(sample_hash=key, response=response)
        if metric in evidence.VERDICTS:
            item.update(response_sha256=hashlib.sha256(response.encode()).hexdigest())
            item[evidence.VERDICTS[metric]] = positive or response == "7"
        items.append(item)
    protocol = strict.read(Path("eval/strict_policy.json"))["metrics"][metric]["protocol"]
    sha = sha256_file(dataset)
    receipt = dict(binding, schema="strict-receipts-v1", hardware="synthetic CPU", elapsed_seconds=.3,
                   gpu_seconds=0, generation=dict(seed=42, top_k=0, top_p=1, temperature=0, max_new_tokens=8),
                   grader_revision="fixture", sandbox_id="fixture", commit="a"*40, tokenizer_sha256=TOKENIZER,
                   metric=metric, protocol=protocol, dataset_sha256=sha, items=items)
    strict.publish(path, receipt)
    return path, dataset, binding, metric, protocol, sha, ids, TOKENIZER


def test_retrieval_regrading_and_uncertainty(tmp_path):
    args = bundle(tmp_path, "longbench")
    measured = evidence.collect(*args)
    assert measured["score"] == pytest.approx(5/6)
    assert measured["interval"]["method"] == "hoeffding"
    assert measured["scoring"] == "local_regrade"
    assert evidence._longbench(dict(task="passage_retrieval_en", answers=["Paragraph 9"]), "") == 0
    with pytest.raises(ValueError, match="Unsupported"):
        evidence._longbench(dict(task="unrecognized", answers=["1"]), "1")
    with pytest.raises(ValueError, match="reference"):
        evidence._longbench(dict(task="passage_count", answers=["none"]), "1")
    data = strict.read(args[0])
    data["items"][0]["score"] = 1
    strict.publish(args[0], data)
    with pytest.raises(ValueError, match="supplied verdicts"):
        evidence.collect(*args)


@pytest.mark.parametrize("metric", sorted(evidence.VERDICTS))
def test_sealed_results_and_verified_fields(tmp_path, metric):
    args = bundle(tmp_path, metric, split="final")
    result = evidence.collect(*args)
    assert result["score"] == .5 and not {"items", "scores"}.intersection(result)
    assert result["interval"]["low"] < .5 < result["interval"]["high"]
    path = args[0]
    for key, value in [
        ("tokenizer_sha256", "b"*64), ("commit", "abc"), ("selection_id", "changed"),
        ("generation", {}), ("dataset_sha256", "b"*64), ("gpu_seconds", -1),
        ("elapsed_seconds", 0), ("grader_revision", ""), ("items", []),
    ]:
        strict.publish(path, dict(strict.read(path), **{key: value}))
        with pytest.raises(ValueError):
            evidence.collect(*args)
        bundle(tmp_path, metric, split="final")
    for key, value in [("response_sha256", "0"*64), (evidence.VERDICTS[metric], 1), ("response", "tampered")]:
        data = strict.read(path)
        data["items"][0][key] = value
        strict.publish(path, data)
        with pytest.raises(ValueError):
            evidence.collect(*args)
        bundle(tmp_path, metric, split="final")
    data = strict.read(path)
    data["items"][1] = data["items"][0]
    strict.publish(path, data)
    with pytest.raises(ValueError, match="Duplicate"):
        evidence.collect(*args)


def matrix(folder, split, selection=None):
    folder.mkdir()
    for name in strict_run.EXTERNAL:
        bundle(folder, name, split=split, selection=selection, positive=True)
    for name in strict_run.LOCAL | set(strict.LOWER):
        rows = []
        for i in range(2):
            row = dict(question=f"{split} question {name} {i}", answer="1")
            if name in strict_run.CHOICE:
                row.update(options=["1", "2"], answer="A")
            elif name in strict.LOWER:
                row = dict(text=f"{split} corpus {i}")
            rows.append(row)
        strict_run.source(folder, name).write_text("".join(json.dumps(r)+"\n" for r in rows))
    strict_run.pin(folder, split)


def test_receipt_mode_runs_all_nine_before_local_inference(tmp_path, monkeypatch):
    assert set(evidence.VERDICTS) | evidence.LOCAL == strict_run.EXTERNAL
    # Interface double for the optional Google Research dependency only.
    calls = []
    def grade(inp, responses):
        calls.append(inp.prompt)
        flag = "7" in responses[inp.prompt] or inp.prompt.startswith("dev ")
        return SimpleNamespace(follow_instruction_list=[flag], follow_all_instructions=flag)
    evaluator = SimpleNamespace(InputExample=SimpleNamespace, test_instruction_following_strict=grade)
    monkeypatch.setitem(sys.modules, "instruction_following_eval", SimpleNamespace(evaluation_lib=evaluator))
    policy = strict.read(Path("eval/strict_policy.json"))
    for rule in policy["metrics"].values():
        rule["min_samples"] = 2
    strict.publish(tmp_path/"training_candidates.json", dict(policy=policy, training_probes=[],
                   candidates=[dict(dir="model", step=1, checkpoint_id="A")]))
    (tmp_path/"training.sha256").write_text("a"*64+"\n")
    dev, held = tmp_path/"dev", tmp_path/"held"
    matrix(dev, "dev")
    monkeypatch.setattr(strict, "verify", lambda e: TOKENIZER)
    monkeypatch.setattr(strict_run, "fixed", lambda *a: 1.)
    monkeypatch.setattr(strict_run, "language", lambda *a: dict(total=2, validation_loss=1., bpb=.5))
    output = tmp_path / "out"
    args = tmp_path, dev, output, "dev", "cpu"
    with pytest.raises(ValueError, match="Mixed"):
        strict_run.run(*args, check=True)
    strict_run.run(*args, check=True, receipts=True)
    assert not output.exists() and not calls
    strict_run.run(*args, receipts=True)
    with pytest.raises(FileExistsError):
        strict_run.run(*args, receipts=True)
    assert len(calls) == 2
    results = strict.read(output/"A.json")["results"]
    assert len(results) == 22 and results["longbench"]["score"] == pytest.approx(5/6)
    assert results["ifeval"]["score"] == 1.
    assert len(list((output/"A").glob("*.receipts.json"))) == 9
    path = output/"A"/"bfcl.receipts.json"
    original = strict.read(path)
    strict.publish(path, dict(original, hardware="changed"))
    with pytest.raises(ValueError, match="archive"):
        strict.select(tmp_path, output, tmp_path/"training.sha256")
    strict.publish(path, original)
    result = strict.select(tmp_path, output, tmp_path/"training.sha256")
    assert result["selected"]["checkpoint_id"] == "A"
    with pytest.raises(ValueError, match="mode"):
        strict_run.run(tmp_path, tmp_path, tmp_path/"held-out", "final", "cpu")
    report = strict.read(output/"A.json")
    strict.publish(tmp_path/"tampered.json", dict(report, split="final", selection_id=result["selection_id"]))
    with pytest.raises(ValueError, match="evidence"):
        strict.final(tmp_path, tmp_path/"tampered.json")

    matrix(held, "final", selection=result["selection_id"])
    target = tmp_path/"held-out"
    args = tmp_path, held, target, "final", "cpu"
    path = held/"A"/"bfcl.receipts.json"
    original = strict.read(path)
    strict.publish(path, dict(original, grader_revision="changed"))
    with pytest.raises(ValueError, match="protocol"):
        strict_run.run(*args, check=True, receipts=True)
    assert not target.exists() and len(calls) == 2
    strict.publish(path, original)
    strict_run.run(*args, check=True, receipts=True)
    assert not target.exists() and len(calls) == 2
    strict_run.run(*args, receipts=True)
    final = strict.read(tmp_path/"final.json")
    assert len(calls) == 4 and len(final["results"]) == 22
    assert final["results"]["ifeval"]["score"] == .5
    assert final["results"]["longbench"]["score"] == pytest.approx(5/6)
    assert "passed" not in final and not (target/"A.json").exists()
    assert not list(target.rglob("*.receipts.json"))
    with pytest.raises(ValueError, match="closed"):
        strict_run.run(*args, receipts=True)
    assert len(calls) == 4


def test_dataset_rejects_ambiguous_prompt(tmp_path):
    path = tmp_path / "humaneval.jsonl"
    path.write_text('{"prompt":"text","prompt":"tampered"}\n')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        strict_run.dataset(tmp_path, "humaneval", sha256_file(path), 1)
