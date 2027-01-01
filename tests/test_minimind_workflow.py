import hashlib
import json
import os
from pathlib import Path
import subprocess
from textwrap import dedent
from types import SimpleNamespace

import pytest

from scripts import fetch_training_corpora as corpora
from scripts.minimind_workflow import bind_workflow, final_checkpoint, verified_evaluation, verified_prepared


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


def test_rlaif_source_is_optional_pinned_and_uses_download_layout(tmp_path, monkeypatch):
    profile = "minimind-mini"
    for name in (*corpora.inventory(profile)[corpora.MINI], "rlaif.jsonl"):
        data = (name + "\n").encode()
        monkeypatch.setitem(corpora.PINS, name, hashlib.sha256(data).hexdigest())
        monkeypatch.setitem(corpora.SIZES, name, len(data))
        if name != "rlaif.jsonl":
            (tmp_path / name).write_bytes(data)
    assert set(corpora.resolve_minimind_training_sources(tmp_path, profile)) == {"base", "sft"}
    with pytest.raises(FileNotFoundError, match="rlaif.jsonl"):
        corpora.resolve_minimind_training_sources(tmp_path, profile, include_rlaif=True)
    reference = tmp_path / corpora.inventory("minimind-full")[corpora.MINI]["rlaif.jsonl"]
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b"rlaif.jsonl\n")
    assert corpora.resolve_minimind_training_sources(tmp_path, profile, include_rlaif=True)["rlaif"] == reference
    reference.write_bytes(b"X" * corpora.SIZES["rlaif.jsonl"])
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        corpora.resolve_minimind_training_sources(tmp_path, profile, include_rlaif=True)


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
    test_dir = output / "test"
    test_dir.mkdir()
    extra = test_dir / "part-000.parquet"
    extra.write_bytes((output / "val" / "part-000.parquet").read_bytes())
    with pytest.raises(ValueError, match="Unexpected Test split"):
        verified_prepared(output, source.name, dev_permyriad=5000, binding=binding)
    extra.unlink()
    test_dir.rmdir()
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


def test_sft_final_requires_original_prepared_data_bytes(tmp_path, monkeypatch):
    from nanochat import checkpoint_selection, tokenizer
    from nanochat.dataset_isolation import fingerprint_sft_files

    root = tmp_path / "checkpoints"
    checkpoint_dir = root / "chatsft_checkpoints" / "fixture"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "labels.json").write_text('{"final":{}}')
    data_dir = tmp_path / "sft"
    files = {
        "train/part-000.parquet": b"train fixture",
        "val/part-000.parquet": b"held-out fixture",
        "coverage.json": b'{"files":{}}',
    }
    legacy_digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        path = data_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        legacy_digest.update(len(name).to_bytes(4, "big") + name.encode("utf-8"))
        legacy_digest.update(len(content).to_bytes(8, "big") + content)
    fingerprint = legacy_digest.hexdigest()
    assert fingerprint_sft_files(data_dir, [data_dir / name for name in files]) == fingerprint
    checkpoint = SimpleNamespace(metadata={
        "user_config": {"sft_dataset_path": str(data_dir)},
        "sft_parent_id": "expected-parent",
        "sft_resume": {"data_fingerprint": fingerprint},
    })
    monkeypatch.setattr(checkpoint_selection, "resolve_checkpoint", lambda *_, **__: checkpoint)
    monkeypatch.setattr(tokenizer.RustBPETokenizer, "from_directory", lambda _: None)
    monkeypatch.setattr(tokenizer, "tokenizer_sha256", lambda _: "snapshot-hash")
    args = (root, "sft", "fixture", tmp_path)
    assert final_checkpoint(*args, data_dir=data_dir, parent_id="expected-parent") is checkpoint
    (data_dir / "train" / "part-000.parquet").write_bytes(b"other fixture")
    with pytest.raises(ValueError, match="different prepared data"):
        final_checkpoint(*args, data_dir=data_dir, parent_id="expected-parent")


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


def test_cached_evaluation_requires_bound_checkpoint_baseline_and_fixture(tmp_path):
    from scripts import minimind_eval

    dialogue = tmp_path / "dialogue.jsonl"
    dialogue.write_text('{"id":"example"}\n')
    receipt = tmp_path / "report.json"
    metadata = {"evaluation_protocol": minimind_eval.EVALUATION_PROTOCOL, "evaluation_mode": "dialogue",
                "evaluation_code_sha256": hashlib.sha256(Path(minimind_eval.__file__).read_bytes()).hexdigest(),
                "evaluation_precision": "float32", "nanochat_checkpoint": "expected", "nanochat_step": 12,
                "nanochat_tokenizer_sha256": "tokenizer", "baseline_profile": "zero",
                "baseline_revision": minimind_eval.ZERO_REVISION, "baseline_weights_sha256": minimind_eval.ZERO_SHA256,
                "baseline_tokenizer_sha256": minimind_eval.BASELINE_FILES["tokenizer.json"],
                "baseline_template_sha256": minimind_eval.BASELINE_FILES["chat_template.jinja"],
                "dialogue_sha256": hashlib.sha256(dialogue.read_bytes()).hexdigest(), "output_tokens": 128,
                "tools_enabled": False,
                "cases": [{"id": "example"}], "finishes": {"nanochat/eos": 1}}
    args = (receipt, "zero", "expected", 12, "tokenizer")
    receipt.write_text(json.dumps(metadata))
    assert verified_evaluation(*args, dialogue=dialogue) == metadata
    for key, value in (("nanochat_checkpoint", "previous"), ("nanochat_step", 11), ("nanochat_tokenizer_sha256", "other"),
                       ("baseline_weights_sha256", "wrong"), ("evaluation_protocol", "legacy"),
                       ("evaluation_code_sha256", "previous-evaluator"), ("tools_enabled", True), ("cases", [])):
        receipt.write_text(json.dumps(dict(metadata, **{key: value})))
        with pytest.raises(ValueError, match="does not match"):
            verified_evaluation(*args, dialogue=dialogue)
    receipt.write_text(json.dumps(metadata))
    dialogue.write_text('{"id":"changed"}\n')
    with pytest.raises(ValueError, match="does not match"):
        verified_evaluation(*args, dialogue=dialogue)

    benchmark = dict(metadata, evaluation_mode="benchmark", tasks=list(minimind_eval.TASKS), limit=None, num_fewshot=0,
                     default_generation_output_tokens=128, nanochat={"metric": 0.0}, minimind={"metric": 1.0})
    receipt.write_text(json.dumps(benchmark))
    assert verified_evaluation(*args) == benchmark
    receipt.write_text(json.dumps(dict(benchmark, default_generation_output_tokens=8)))
    with pytest.raises(ValueError, match="does not match"):
        verified_evaluation(*args)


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
                if "--rlaif" in values:
                    print(Path(values[0]) / "rlaif.jsonl")
            elif action == "verify-prepared" and "--tokenizer-dir" in values:
                print(json.dumps({"single_turn": {"rows": 1}, "reasoning": {"rows": 1},
                                  "tools": {"rows": 1, "complete_tool_episodes": int(not os.getenv("TEST_FINISH_ONLY"))}}))
            elif action == "verify-evaluation":
                if json.loads(Path(values[0]).read_text()).get("nanochat_checkpoint") != values[2]:
                    sys.exit("Evaluation receipt describes a different checkpoint")
            elif action == "final":
                root, stage, tag = Path(values[0]), values[1], values[2]
                if (completed / tag).exists():
                    family = "base_checkpoints" if stage == "base" else "chatsft_checkpoints"
                    print(f"2\\t{tag}-id\\t{root / family / tag}")
        elif module in ("scripts.tok_train", "scripts.prepare_minimind", "scripts.prepare_downloads"):
            Path(args[args.index("--output-dir" if module == "scripts.tok_train" else "--output") + 1]).mkdir(exist_ok=True)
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

    verified_sft = next(i for i, row in enumerate(rows)
                        if row[:2] == ["scripts.minimind_workflow", "verify-prepared"] and "--tokenizer-dir" in row)
    assert verified_sft < rows.index(training[0]), "SFT coverage must be verified before consuming Base GPU time"
    assert sum(row[0] == "scripts.tok_train" for row in rows) == 2, "Resume must verify the cached tokenizer"

    receipt = work / "dialogue.json"
    receipt.write_text('{"nanochat_checkpoint":"wrong"}')
    (work / "benchmark.json").write_text('{"nanochat_checkpoint":"workflow-test-sft-id"}')
    fake_zero_weights = tmp_path / "fixture.pth"
    fake_zero_weights.touch()
    cached = subprocess.run([*command, "--resume", "--evaluate"], cwd=repo,
                            env=dict(env, MINIMIND_ZERO_WEIGHTS=str(fake_zero_weights)), capture_output=True, text=True)
    assert cached.returncode != 0 and "different checkpoint" in cached.stdout

    data_work = tmp_path / "prepare only"
    data_calls = tmp_path / "data-calls.jsonl"
    protected = tmp_path / "protected questions.jsonl"
    protected.write_text('{"question":"held out"}\n')
    data_env = dict(env, NANOCHAT_BASE_DIR=str(data_work / "checkpoints"), TEST_MINIMIND_CALLS=str(data_calls))
    prepare = [*command[:3], str(data_work), "zero", "--prepare-only", "--prepare-rlaif",
               "--rlaif-protected-questions", str(protected)]
    result = subprocess.run(prepare, cwd=repo, env=data_env, capture_output=True, text=True, check=True)
    assert "Verified MiniMind zero training inputs" in result.stdout
    data_rows = [json.loads(line) for line in data_calls.read_text().splitlines()]
    intake = next(row for row in data_rows if row[0] == "scripts.prepare_downloads" and "--rollout-only" in row)
    verify = next(row for row in data_rows if row[:2] == ["scripts.minimind_workflow", "verify-rlaif"])
    protection = ["--protect-sft-val", str(data_work / "sft"), "--protect-questions", str(protected)]
    assert intake[-4:] == verify[-4:] == protection
    assert not any(row[0] in {"scripts.base_train", "scripts.chat_sft"} for row in data_rows)
    finish = subprocess.run([*prepare, "--resume"], cwd=repo, env=dict(data_env, TEST_FINISH_ONLY="1"),
                            capture_output=True, text=True)
    assert finish.returncode != 0 and "complete executable tool coverage" in finish.stdout
