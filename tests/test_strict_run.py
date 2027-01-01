import json
from pathlib import Path

import pytest

from eval import strict_run as runner
from eval import strict
from eval.fixed_scoring import summarize_results
from eval.prepare import convert


def prepare(folder, split, policy, selection=None):
    folder.mkdir()
    (folder/"A").mkdir()
    for key in strict.REQUIRED:
        path = runner.source(folder, key)
        rows = []
        for index in range(2):
            prompt = f"{split} {key} {index}"
            if key in strict.LOWER:
                row = dict(text=prompt)
            elif key in runner.EXTERNAL:
                row = dict(prompt=prompt)
            elif key in runner.CHOICE:
                row = dict(question=prompt, options=["1", "2"], answer="A")
            else:
                row = dict(question=prompt, answer="1")
            rows.append(row)
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        if key in runner.EXTERNAL:
            scores = {runner.prompt_key(r["prompt"]).hex(): 1 for r in rows}
            data = dict(scores=scores, metric=key, checkpoint_id="A", split=split,
                        protocol=policy["metrics"][key]["protocol"], dataset_sha256=runner.sha256_file(path))
            if selection:
                data["selection_id"] = selection
            strict.publish(folder/"A"/(key+".json"), data)
    runner.pin(folder, split)


def test_full_cycle(tmp_path, monkeypatch):
    policy = strict.read(Path("eval/strict_policy.json"))
    for rule in policy["metrics"].values():
        rule["min_samples"] = 2
    inventory = tmp_path/"training.sha256"
    inventory.write_text("a"*64+"\n")
    strict.publish(tmp_path/"training_candidates.json", dict(policy=policy, training_probes=["b"*64],
                   candidates=[dict(dir="model", step=1, checkpoint_id="A")]))
    dev, held = tmp_path/"dev", tmp_path/"held"
    prepare(dev, "dev", policy)
    monkeypatch.setattr(strict, "verify", lambda entry: None)
    seen = []
    monkeypatch.setattr(runner, "fixed", lambda k, *a: seen.append(k) or 1.)
    monkeypatch.setattr(runner, "language", lambda *a: dict(total=2, validation_loss=1., bpb=.5))
    out = tmp_path/"reports"
    runner.run(tmp_path, dev, out, "dev", "cpu", check=True)
    assert not out.exists() and not seen
    runner.run(tmp_path, dev, out, "dev", "cpu")
    assert set(seen) == runner.LOCAL and len(seen) == 11
    selection = strict.select(tmp_path, out, inventory)
    prepare(held, "final", policy, selection["selection_id"])
    target = tmp_path/"final-reports"
    path = held/"A"/"bfcl.json"
    evidence = strict.read(path)
    for invalid in (dict(evidence, selection_id="x"), dict(evidence, scores={}),
                    dict(evidence, scores=dict.fromkeys(evidence["scores"], .5))):
        strict.publish(path, invalid)
        with pytest.raises(ValueError):
            runner.run(tmp_path, held, target, "final", "cpu")
        assert not target.exists() and len(seen) == 11
    strict.publish(path, evidence)
    runner.run(tmp_path, held, target, "final", "cpu")
    assert len(strict.read(tmp_path/"final.json")["results"]) == 22
    assert not (target/"A.json").exists()
    assert (target/"A"/"scores.md").read_text().count("外部逐题评分") == 9
    with pytest.raises(ValueError, match="closed"):
        runner.run(tmp_path, held, target, "final", "cpu")


def test_dataset_checks(tmp_path):
    path = tmp_path/"gsm8k.jsonl"
    path.write_text('{"question":"one","answer":"1"}\n'*2)
    with pytest.raises(ValueError, match="Duplicate"):
        runner.dataset(tmp_path, "gsm8k", runner.sha256_file(path), 2)
    with pytest.raises(ValueError, match="changed"):
        runner.dataset(tmp_path, "gsm8k", "a"*64, 2)
    with pytest.raises(ValueError, match="Missing dataset"):
        runner.pin(tmp_path, "dev")


def test_gsm8k_acceptance_requires_both_final_marker_and_eos(tmp_path, monkeypatch):
    cases = [convert("gsm8k", dict(question=f"Question {index}", answer="42"), index)
             for index in range(4)]
    responses = zip(("#### 42", "#### 42", "I do not know, the intermediate result was 42", "#### 43"),
                    ("eos", "length", "eos", "bos"), strict=True)
    predictions, generation = {}, {}
    for case, (completion, reason) in zip(cases, responses, strict=True):
        predictions[case["id"]] = completion
        generation[case["id"]] = dict(
            completion=completion, finish_reason=reason, visible_output_tokens=3, generated_tokens=3,
            repeated_3gram_ratio=0., replacement_character_count=0, tool_tokens=0,
            tool_call_count=0, tool_success_count=0, tool_failure_count=0,
        )
    report = summarize_results(cases, predictions, generation_info=generation)
    stats = report["gsm8k_final"]
    assert (stats["numeric_diagnostic_correct"], stats["format_valid"], stats["marked_correct"]) == (3, 3, 2)
    assert (stats["completed_eos"], stats["truncated"], stats["stopped_bos"]) == (2, 1, 1)
    assert stats["acceptance_correct"] == 1
    assert report["items"][1]["normalized_correct"] is True
    assert report["items"][1]["acceptance_correct"] is False
    evaluated = tmp_path / "evaluated.json"
    detail = tmp_path / "detail.json"
    monkeypatch.setattr(runner, "evaluate_dev", lambda *_: evaluated)
    evaluated.write_text(json.dumps(report))
    entry = {"dir": "unused", "step": 0, "checkpoint_id": "unused"}
    assert runner.fixed("gsm8k", cases, entry, "cpu", detail) == .25
    assert strict.read(detail)["gsm8k_final"] == stats
    evaluated.write_text(json.dumps(summarize_results(cases, predictions)))
    with pytest.raises(ValueError, match="terminal evidence"):
        runner.fixed("gsm8k", cases, entry, "cpu", None)
