"""Strict evaluation keeps both question identities from preflight through holdout."""

import json
from pathlib import Path

import pytest

from data.session_identity import SESSION_VERSION, compact_hash
from eval import collect_dev, run_matrix, strict, strict_run
from nanochat.training_routes.admission import prompt_key


def test_session_inventory_and_probe_coverage(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"turns": ["Ａ B", "answer", "问 题"]}), encoding="utf8")
    exact = [prompt_key(t).hex() for t in ("Ａ B", "问 题")]
    compact = [compact_hash(t) for t in ("ab", "问题")]
    assert list(strict.inventory_keys([path])) == exact
    assert list(strict.inventory_keys([path], session_isolation=True)) == [
        exact[0], compact[0], exact[1], compact[1]]
    cases = [dict(messages=[dict(role="user", content=t) for t in ("Ａ B", "问 题")])]
    assert strict.training_hashes([], cases, None, None, session_isolation=True) == sorted(set(exact + compact))


def _matrix(tmp_path, policy, split, first):
    metrics = {}
    for name, rule in policy["metrics"].items():
        path = tmp_path / f"{split}-{name}.jsonl"
        language = name in strict.LOWER
        field = "text" if language else "prompt"
        with path.open("w", encoding="utf8") as stream:
            for i in range(rule["min_samples"]):
                text = first if name == "math" and i == 0 else f"{split}-{name}-{i}"
                print(json.dumps({field: text}), file=stream)
        cfg = (dict(type="language", corpus=str(path), window=64) if language else
               dict(type="runner", argv=["trusted-adapter"], dataset=str(path)))
        metrics[name] = dict(cfg, protocol=rule["protocol"], sha256=run_matrix.cap.sha256_file(path))
    return dict(split=split, metrics=metrics)


def test_session_preflight_import_selection_and_holdout(tmp_path, monkeypatch):
    policy = strict.read(Path("eval/strict_policy.json"))
    inventory = tmp_path / "training.sha256"
    inventory.write_text("a" * 64 + "\n", encoding="ascii")
    pool = dict(policy=policy, candidates=[dict(checkpoint_id="A")], session_isolation=SESSION_VERSION,
                training_probes=[compact_hash("HELLO WORLD")])
    candidates = tmp_path / "training_candidates.json"
    strict.publish(candidates, pool)
    monkeypatch.setattr(strict, "verify", lambda entry: None)
    calls = []
    monkeypatch.setattr(run_matrix, "measure", lambda name, *args: calls.append(name) or 1.0)
    dev = _matrix(tmp_path, policy, "dev", "He lloWorld")
    with pytest.raises(ValueError, match="overlap training probes"):
        run_matrix.run(tmp_path, dev, "dev")
    assert not calls
    pool["training_probes"] = [compact_hash("training probe")]
    strict.publish(candidates, pool)
    reports = run_matrix.run(tmp_path, dev, "dev")
    assert len(calls) == len(strict.REQUIRED)
    path = reports / "A" / "math.json"
    original = strict.read(path)
    tampered = strict.read(path)
    del tampered["results"]["math"]["compact_hashes"]
    strict.publish(path, tampered)
    with pytest.raises(ValueError, match="SHA-256"):
        collect_dev.collect(tmp_path, reports, tmp_path / "imported")
    strict.publish(path, original)
    assert collect_dev.collect(tmp_path, reports, tmp_path / "imported") == {}
    full = strict.read(reports / "A.json")
    full["results"]["math"]["compact_hashes"].reverse()
    strict.publish(reports / "A.json", full)
    with pytest.raises(ValueError, match="compact hashes"):
        strict.select(tmp_path, reports, inventory)
    assert not (tmp_path / "selection.json").exists()
    strict.select(tmp_path, tmp_path / "imported", inventory)
    frozen = strict.read(tmp_path / "selection.json")
    excluded = strict.read(tmp_path / "selection_exclusions.json")
    assert frozen["session_isolation"] == excluded["session_isolation"] == SESSION_VERSION
    assert compact_hash("hello world") in excluded["hashes"]
    final = _matrix(tmp_path, policy, "final", "ＨＥＬＬＯ world")
    with pytest.raises(ValueError, match="overlap"):
        run_matrix.run(tmp_path, final, "final")
    assert len(calls) == len(strict.REQUIRED)
    final = _matrix(tmp_path, policy, "final", "new question")
    run_matrix.run(tmp_path, final, "final")
    summary = strict.read(tmp_path / "final.json")
    assert summary["session_isolation"] == SESSION_VERSION
    assert len(summary["results"]) == len(strict.REQUIRED)
    assert "session_source" not in json.dumps(summary)


def test_raw_dataset_session_keys_reject_duplicate_and_changed_content(tmp_path):
    path = tmp_path / "gsm8k.jsonl"
    prompts = ["My question", "MYQUESTION"]
    path.write_text("".join(json.dumps(dict(question=q, answer="1")) + "\n" for q in prompts))
    sha = strict_run.sha256_file(path)
    _, ids, _ = strict_run.dataset(tmp_path, "gsm8k", sha, 2)
    with pytest.raises(ValueError, match="duplicate"):
        strict.session_fields("gsm8k", path, "raw", sha, ids)
    path.write_text('{"question":"changed","answer":"1"}\n')
    with pytest.raises(ValueError, match="prompt mismatch"):
        strict.session_fields("gsm8k", path, "raw", sha, ids)
    with pytest.raises(ValueError, match="Unsupported"):
        strict.session_binding(dict(session_isolation=True))
