import hashlib
import json
import os
from pathlib import Path
import subprocess
from textwrap import dedent
from types import SimpleNamespace

import pytest

from scripts import fetch_training_corpora as corpora
from scripts.minimind_workflow import bind_workflow, final_checkpoint, verified_prepared


def test_sources_support_existing_flat_manifest_and_reject_layout_conflict(tmp_path, monkeypatch):
    files = corpora.inventory("minimind-mini")[corpora.MINI]
    records = []
    for name, relative in files.items():
        data = (name + "\n").encode()
        monkeypatch.setitem(corpora.PINS, name, hashlib.sha256(data).hexdigest())
        monkeypatch.setitem(corpora.SIZES, name, len(data))
        flat = tmp_path / name
        layered = tmp_path / relative
        layered.parent.mkdir(parents=True)
        flat.write_bytes(data)
        layered.write_bytes(data)
        records.append({"repo": corpora.MINI, "name": name, "relative": name, "revision": "a" * 40,
                        "size": len(data), "sha256": corpora.PINS[name]})
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(records))

    resolved = corpora.resolve_minimind_training_sources(tmp_path, "minimind-mini")
    assert resolved == {"base": tmp_path / "pretrain_t2t_mini.jsonl", "sft": tmp_path / "sft_t2t_mini.jsonl"}
    first = records[0]["name"]
    layered = tmp_path / files[first]
    layered.write_bytes(b"X" * corpora.SIZES[first])
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        corpora.resolve_minimind_training_sources(tmp_path, "minimind-mini")
    layered.write_bytes((first + "\n").encode())
    records[0]["relative"] = "../unexpected.jsonl"
    manifest.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="source manifest entry"):
        corpora.resolve_minimind_training_sources(tmp_path, "minimind-mini")


def test_workflow_resume_requires_same_profile_and_checkpoint_identity(tmp_path):
    work = tmp_path / "zero"
    work.mkdir()
    checkpoints = work / "checkpoints"
    bind_workflow(work, "zero", "example", checkpoints)
    bind_workflow(work, "zero", "example", checkpoints, resume=True)
    with pytest.raises(ValueError, match="different profile"):
        bind_workflow(work, "full", "example", checkpoints, resume=True)
    with pytest.raises(ValueError, match="different profile"):
        bind_workflow(work, "zero", "example", tmp_path / "foreign", resume=True)
    with pytest.raises(ValueError, match="already exists"):
        bind_workflow(work, "zero", "example", checkpoints)


def test_prepared_reuse_checks_snapshot_and_parquet_bytes(tmp_path, monkeypatch):
    from data.parquet.quality import raw_hash, sha256_file
    from data.session_identity import compact_hash
    from scripts.prepare_minimind import prepare

    source = tmp_path / "pretrain_t2t_mini.jsonl"
    texts = [next(f"Verified fixture row {i}" for i in range(100)
                  if (int(raw_hash([42, compact_hash(f"Verified fixture row {i}")]), 16) % 10000 < 5000)
                  == validation) for validation in (True, False)]
    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
    digest = sha256_file(source)
    monkeypatch.setitem(corpora.PINS, source.name, digest)
    output = tmp_path / "base"
    binding = tmp_path / "base-data.sha256"
    prepare(source, output, digest, dev_permyriad=5000)
    report = verified_prepared(output, source.name, dev_permyriad=5000, binding=binding)
    assert verified_prepared(output, source.name, dev_permyriad=5000, binding=binding) == report

    coverage = output / "coverage.json"
    original = coverage.read_bytes()
    coverage.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="workflow snapshot"):
        verified_prepared(output, source.name, dev_permyriad=5000, binding=binding)
    coverage.write_bytes(original)
    (output / "train" / "part-000.parquet").write_bytes(b"invalid shard")
    with pytest.raises(ValueError, match="Parquet contents"):
        verified_prepared(output, source.name, dev_permyriad=5000, binding=binding)


def test_base_final_accepts_single_checkpoint_dataset_path_list(tmp_path, monkeypatch):
    from nanochat import checkpoint_selection, tokenizer

    root = tmp_path / "checkpoints"
    checkpoint_dir = root / "base_checkpoints" / "fixture"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "labels.json").write_text('{"final":{}}')
    data_dir = tmp_path / "base"
    data_dir.mkdir()
    relative = "train/part-000.parquet"
    (data_dir / "coverage.json").write_text(json.dumps({"files": {relative: "same-hash"}}))
    checkpoint = SimpleNamespace(metadata={
        "user_config": {"dataset_path": [str(data_dir)]},
        "training_data_identity": {"shards": [{"path": str(data_dir / relative), "sha256": "same-hash"}]},
    })
    monkeypatch.setattr(checkpoint_selection, "resolve_checkpoint", lambda *_, **__: checkpoint)
    monkeypatch.setattr(tokenizer.RustBPETokenizer, "from_directory", lambda _: None)
    monkeypatch.setattr(tokenizer, "tokenizer_sha256", lambda _: "snapshot-hash")
    assert final_checkpoint(root, "base", "fixture", tmp_path, data_dir=data_dir) is checkpoint
    with pytest.raises(ValueError, match="different dataset"):
        final_checkpoint(root, "base", "fixture", tmp_path, data_dir=tmp_path / "foreign")


def test_minimind_dialogue_uses_tokenizer_eos_when_generation_config_omits_it(tmp_path, monkeypatch):
    import torch

    from eval import fixed_scoring
    from nanochat import engine
    from scripts import minimind_eval

    fixture = tmp_path / "dialogue.jsonl"
    fixture.write_text('{"id":"question","messages":[{"role":"user","content":"Hello"}]}\n', encoding="utf-8")
    args = SimpleNamespace(dialogue=fixture, output_tokens=4)
    native_tokenizer = SimpleNamespace(render_for_completion=lambda _: [1])
    baseline_tokenizer = SimpleNamespace(
        eos_token_id=2, pad_token_id=0,
        apply_chat_template=lambda *args, **kwargs: torch.tensor([[1]]),
        decode=lambda ids, **kwargs: "answer" if ids == [9, 2] else "unexpected",
    )

    def generate(**kwargs):
        assert kwargs["eos_token_id"] == 2
        assert kwargs["pad_token_id"] == 0
        return torch.tensor([[1, 9, 2]])

    baseline = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=None), generate=generate)
    monkeypatch.setattr(engine, "Engine", lambda model, tokenizer: object())
    monkeypatch.setattr(fixed_scoring, "collect_generation", lambda *args, **kwargs: {"finish_reason": "length"})
    report = minimind_eval.dialogue(args, None, native_tokenizer, baseline, baseline_tokenizer, torch.device("cpu"), 8)
    assert report["finishes"]["minimind/eos"] == 1
    assert report["cases"][0]["minimind"]["completion"] == "answer"


def test_minimind_paired_accuracy_counts_disagreements_on_same_documents():
    from scripts.minimind_eval import paired_accuracy

    native = {"task": [{"doc_id": i, "doc_hash": str(i), "acc": score} for i, score in enumerate([1, 0, 1, 1])]}
    baseline = {"task": [{"doc_id": i, "doc_hash": str(i), "acc": score} for i, score in enumerate([0, 1, 0, 1])]}
    assert paired_accuracy(native, baseline) == {
        "task": {"acc": {"n": 4, "nanochat_only": 2, "minimind_only": 1, "difference": 0.25}}
    }
    baseline["task"].reverse()
    with pytest.raises(ValueError, match="Benchmark inputs differ"):
        paired_accuracy(native, baseline)


@pytest.mark.skipif(os.name != "posix", reason="MiniMind launchers execute in WSL/Linux Bash")
def test_minimind_launchers_select_profile_and_resume_without_fresh_options(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    spy = tmp_path / "python-spy"
    spy.write_text('#!/usr/bin/env python3\nimport json, os, sys\n'
                   'print(json.dumps({"args": sys.argv[1:], "budget": os.getenv("NANOCHAT_TRAINING_OPS")}))\n')
    spy.chmod(0o755)
    env = dict(os.environ, MINIMIND_PYTHON=str(spy), MINIMIND_PROFILE="zero", MINIMIND_TAG="fixture",
               NANOCHAT_TRAINING_OPS="")

    def run(stage, *flags, check=True):
        result = subprocess.run(["bash", "runs/minimind_64m.sh", stage, str(tmp_path), *flags],
                                cwd=repo, env=env, capture_output=True, text=True, check=check)
        return json.loads(result.stdout) if check else result

    base = run("base")
    assert json.loads(Path(base["budget"]).read_text())["training_budget"]["max_epoch"] == 1
    assert "--matrix-optimizer=adamw" in base["args"]
    assert "--finalize-at-epoch-cap" in base["args"]
    assert not any(arg.startswith("--num-iterations") for arg in base["args"])
    resumed = run("base", "--resume-from-step", "4")["args"]
    assert not any(arg.startswith("--tokenizer-dir") for arg in resumed)
    assert "--model-tag=fixture" in resumed
    sft = run("sft")["args"]
    assert "--num-iterations=-1" in sft and "--load-optimizer=0" in sft
    assert "--init-model-tag=fixture" in sft
    resumed = run("sft", "--resume-step=2")["args"]
    assert "--model-tag=fixture-sft" in resumed
    assert not any(arg.startswith(("--init-model-tag", "--load-optimizer")) for arg in resumed)
    assert "only one SFT pass" in run("sft-second", check=False).stderr
    env["MINIMIND_PROFILE"] = "full"
    full = run("base")
    assert json.loads(Path(full["budget"]).read_text())["training_budget"]["max_epoch"] == 2
    assert "--init-model-tag=fixture-sft" in run("sft-second")["args"]


@pytest.mark.skipif(os.name != "posix", reason="MiniMind launchers execute in WSL/Linux Bash")
def test_zero_workflow_selects_first_sft_final_and_skips_committed_stages(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    raw = tmp_path / "local raw files"
    raw.mkdir()
    work = tmp_path / "local zero run"
    work.mkdir()
    spy = tmp_path / "python-spy"
    spy.write_text(dedent('''\
        #!/usr/bin/env python3
        import json, os, sys
        from pathlib import Path

        if sys.argv[1] == "-":
            os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
        _, module, *args = sys.argv[1:]
        calls = Path(os.environ["TEST_MINIMIND_CALLS"])
        completed = calls.parent / "completed"
        completed.mkdir(exist_ok=True)
        with calls.open("a") as stream:
            stream.write(json.dumps([module, *args]) + "\\n")
        if module == "scripts.minimind_workflow":
            action, *values = args
            if action == "sources":
                print(Path(values[0]) / "pretrain_t2t_mini.jsonl")
                print(Path(values[0]) / "sft_t2t_mini.jsonl")
            elif action == "verify-prepared" and "--tokenizer-dir" in values:
                print('{"single_turn":{"rows":1},"reasoning":{"rows":1},"tools":{"rows":1}}')
            elif action == "final":
                root, stage, tag = Path(values[0]), values[1], values[2]
                if (completed / tag).exists():
                    family = "base_checkpoints" if stage == "base" else "chatsft_checkpoints"
                    print(f"2\\t{tag}-id\\t{root / family / tag}")
        elif module in ("scripts.tok_train", "scripts.prepare_minimind"):
            Path(args[args.index("--output-dir" if module == "scripts.tok_train" else "--output") + 1]).mkdir()
        else:
            model_tag = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--model-tag="))
            (completed / model_tag).touch()
        '''), encoding="utf-8")
    spy.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    env = dict(os.environ, MINIMIND_PYTHON=str(spy), MINIMIND_TAG="workflow-test", TEST_MINIMIND_CALLS=str(calls),
               NANOCHAT_BASE_DIR=str(work / "checkpoints"), MINIMIND_OFFICIAL_DIR=str(tmp_path / "missing"))
    command = ["bash", "runs/minimind_stages.sh", str(raw), str(work), "zero"]
    result = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, check=True)
    assert "Final MiniMind zero checkpoint at step 2 (workflow-test-sft-id)" in result.stdout
    result = subprocess.run([*command, "--resume"], cwd=repo, env=env, capture_output=True, text=True, check=True)
    assert "already has a verified final checkpoint" in result.stdout
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    training = [row for row in rows if row[0] in {"scripts.base_train", "scripts.chat_sft"}]
    assert [row[0] for row in training] == ["scripts.base_train", "scripts.chat_sft"]
    assert "--init-checkpoint-id" in training[1]
    assert "workflow-test-id" in training[1]
