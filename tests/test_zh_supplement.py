"""Exercise the generated bundle and the DPO/RLVR/held-out evaluator contracts."""
import hashlib
import json
import re

import pytest

from nanochat.rollout import specification, verify
from nanochat.training_routes.admission import SplitGuard
from scripts.prepare_zh_supplement import EXPECTED, _audit, _preferences, generate, publish


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic") / "bundle"
    manifest = publish(path)
    return path, manifest


def test_publication_integrity_and_counts(bundle):
    root, manifest = bundle
    assert json.loads((root / "manifest.json").read_text()) == manifest
    assert set(manifest["files"]) == {f"{key}.jsonl" for key in EXPECTED}
    for key, count in EXPECTED.items():
        filename = key + ".jsonl"
        raw = (root / filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest["files"][filename]["sha256"]
        assert len(raw.splitlines()) == count
    with pytest.raises(FileExistsError):
        publish(root)


def test_binding_positives_and_counterfactuals_are_independently_verifiable(bundle):
    root, _ = bundle
    guard = SplitGuard("dpo")
    for split in ("dev", "train"):
        for s in (root / f"dpo/{split}.jsonl").read_text().splitlines():
            r = json.loads(s)
            guard.check(r, split == "dev")
            evidence, question = r["prompt"].split("\n")
            codes = dict(re.findall(r"(..)的取件码是([0-9]{4})。", evidence))
            route = dict(re.findall(r"(..)的包裹在(.)柜。", evidence))
            entity, = (name for name in (route or codes) if name in question)
            key = route[entity] + "柜" if route else entity
            assert codes[key] == r["chosen"]
            assert set(codes.values()) == {r["chosen"], r["rejected"]}


def test_actual_rlvr_acceptance_and_exact_scores(bundle):
    root, _ = bundle
    guard = SplitGuard("rlvr")
    for split in ("dev", "train"):
        for s in (root / f"rlvr/{split}.jsonl").read_text().splitlines():
            row = json.loads(s)
            guard.check(row, split == "dev")
            answer = row["answer"]
            name, _, history, env, _ = specification(row, "mixed", answer)
            assert verify(name, answer, answer, history, env)
            assert not verify(name, answer, "wrong", history, env)


def test_duplicate_prompt_and_broken_contrasts_fail_closed():
    rows = generate(23)
    rows["sft/dev"][0]["messages"] = rows["sft/train"][0]["messages"]
    with pytest.raises(ValueError, match="overlap"):
        _audit(rows)
    with pytest.raises(ValueError, match="incomplete"):
        list(_preferences(rows["sft/train"][:1]))
