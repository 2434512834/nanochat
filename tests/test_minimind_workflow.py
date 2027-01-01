import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import fetch_training_corpora as corpora
from scripts.minimind_workflow import bind_workflow, final_checkpoint, sft_dataset_name, verified_evaluation, verified_prepared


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
    with pytest.raises(ValueError, match="workflow snapshot"):
        verified_prepared(output, source.name, dev_permyriad=5000, binding=binding, require_existing_binding=True)
    assert not binding.exists()
    report = verified_prepared(output, source.name, dev_permyriad=5000, binding=binding)
    assert verified_prepared(output, source.name, dev_permyriad=5000, binding=binding,
                             require_existing_binding=True) == report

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
    files = {}
    for split in ("train", "val"):
        path = data_dir / split / "part-000.parquet"
        path.parent.mkdir()
        path.write_bytes(split.encode())
        files[path.relative_to(data_dir).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    coverage = data_dir / "coverage.json"
    coverage.write_text(json.dumps({"files": files}))
    original = coverage.read_bytes()
    binding = tmp_path / "base-data.sha256"
    binding.write_text(hashlib.sha256(original).hexdigest())
    checkpoint = SimpleNamespace(metadata={
        "user_config": {"dataset_path": [str(data_dir)]},
        "training_data_identity": {"shards": [{"path": str(data_dir / name), "sha256": digest}
                                              for name, digest in files.items()]},
    })
    monkeypatch.setattr(checkpoint_selection, "resolve_checkpoint", lambda *_, **__: checkpoint)
    monkeypatch.setattr(tokenizer.RustBPETokenizer, "from_directory", lambda _: None)
    monkeypatch.setattr(tokenizer, "tokenizer_sha256", lambda _: "snapshot-hash")
    args = (root, "base", "fixture", tmp_path)
    assert final_checkpoint(*args, data_dir=data_dir, binding=binding) is checkpoint
    with pytest.raises(ValueError, match="different dataset"):
        final_checkpoint(*args, data_dir=tmp_path / "foreign", binding=binding)
    with pytest.raises(ValueError, match="coverage binding"):
        final_checkpoint(*args, data_dir=data_dir)
    (data_dir / "test").mkdir()
    extra = data_dir / "test" / "part-000.parquet"
    extra.write_bytes(b"added after training")
    with pytest.raises(ValueError, match="Unexpected Test split"):
        final_checkpoint(*args, data_dir=data_dir, binding=binding)
    extra.unlink()
    extra.parent.rmdir()
    stray = data_dir / "unlisted.parquet"
    stray.touch()
    with pytest.raises(ValueError, match="unexpected.*Parquet"):
        final_checkpoint(*args, data_dir=data_dir, binding=binding)
    stray.unlink()
    coverage.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="workflow snapshot"):
        final_checkpoint(*args, data_dir=data_dir, binding=binding)
    coverage.write_bytes(original)
    (data_dir / "train" / "part-000.parquet").write_bytes(b"other")
    with pytest.raises(ValueError, match="different Parquet contents"):
        final_checkpoint(*args, data_dir=data_dir, binding=binding)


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


def test_workflow_filters_both_directions_and_binds_the_isolated_sft(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.minimind_isolation import isolate_sft
    from scripts.prepare_minimind import BASE_SCHEMA, SFT_SCHEMA

    def publish(stage, schema, splits, **config):
        directory = tmp_path / stage
        files = {}
        for split, rows in splits.items():
            shard = directory / split / "part-000.parquet"
            shard.parent.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), shard)
            files[shard.relative_to(directory).as_posix()] = hashlib.sha256(shard.read_bytes()).hexdigest()
        report = json.dumps({**config, "files": files}).encode()
        (directory / "coverage.json").write_bytes(report)
        (tmp_path / f"{stage}-data.sha256").write_text(hashlib.sha256(report).hexdigest())

    def base(text, sample_id):
        return {"text": text, "sample_id": sample_id}

    def dialogue(prompt, sample_id, kind="single_turn", observation=False):
        messages = [{"role": "user", "content": prompt}]
        if observation:
            messages += [{"role": "assistant", "content": '{"action":{"tool":"calculator"}}'},
                         {"role": "user", "content": '{"result":42}', "metadata": {"observation": True}}]
        messages.append({"role": "assistant", "content": "42"})
        return {"text": "\n".join(turn["content"] for turn in messages), "sample_id": sample_id,
                "messages_json": json.dumps({"messages": messages, "task": kind})}

    publish("base", BASE_SCHEMA, {"train": [base("Seen  Question", "base-train"), base("Seen full\n42", "flat")],
                                   "val": [base("Reserved Question", "base-val")]})
    publish("sft", SFT_SCHEMA, {
        "train": [dialogue("reservedquestion", "training-overlap"), dialogue("Independent training", "train"),
                  dialogue("Finish only", "finish", "tools"), dialogue("Calculate", "call", "tools", observation=True)],
        "val": [dialogue("seen question", "validation-overlap"), dialogue("Seen full", "flattened-overlap"),
                dialogue("Independent validation", "val")],
    }, **dict.fromkeys(("source", "source_sha256", "converter_sha256", "context", "tokenizer_sha256", "vocab_size",
                      "chat_protocol", "tool_action_format"), "fixture"))

    report = isolate_sft(tmp_path)
    assert report["removed_sample_ids"] == {"train": ["training-overlap"],
                                           "val": ["validation-overlap", "flattened-overlap"]}
    assert report["coverage"]["train"]["tools"] == {"rows": 2, "complete_tool_episodes": 1}
    assert report["coverage"]["val"] == {"single_turn": {"rows": 1}}
    for split, expected in (("train", ["train", "finish", "call"]), ("val", ["val"])):
        path = tmp_path / "sft-isolated" / split / "part-000.parquet"
        assert pq.read_table(path, columns=["sample_id"])["sample_id"].to_pylist() == expected
    assert isolate_sft(tmp_path) == report
    original = tmp_path / "base" / "train" / "part-000.parquet"
    original_bytes = original.read_bytes()
    original.write_bytes(b"changed original input")
    with pytest.raises(ValueError, match="input differs from the isolation snapshot"):
        isolate_sft(tmp_path)
    original.write_bytes(original_bytes)
    coverage = tmp_path / "sft-isolated" / "coverage.json"
    coverage.write_bytes(coverage.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="workflow snapshot"):
        isolate_sft(tmp_path)


def test_sft_dataset_selection_uses_saved_path_when_both_artifacts_exist(tmp_path, monkeypatch):
    from nanochat import checkpoint_manager

    directory = tmp_path / "checkpoints"
    directory.mkdir()
    (tmp_path / "sft").mkdir()
    (tmp_path / "sft-isolated").mkdir()
    saved = {2: tmp_path / "sft", 4: tmp_path / "sft-isolated", 6: tmp_path / "unrelated"}
    monkeypatch.setattr(checkpoint_manager, "_read_metadata",
                        lambda _directory, step: {"user_config": {"sft_dataset_path": str(saved[step])}})
    monkeypatch.setattr(checkpoint_manager, "find_last_step", lambda _directory, *, purpose: 2)
    assert sft_dataset_name(tmp_path, directory) == "sft"
    label = directory / "labels.json"
    label.write_text('{"final":{"step":4}}')
    assert sft_dataset_name(tmp_path, directory) == "sft-isolated"
    label.write_text('{"final":{"step":6}}')
    with pytest.raises(ValueError, match="outside this workflow"):
        sft_dataset_name(tmp_path, directory)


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

    tasks = list(minimind_eval.TASKS)
    benchmark = dict(metadata, evaluation_mode="benchmark", tasks=tasks, limit=None, num_fewshot=0,
                     default_generation_output_tokens=128,
                     nanochat={task: {"acc,none": 0.0} for task in tasks},
                     minimind={task: {"acc,none": 1.0} for task in tasks},
                     sample_fingerprints={task: {"rows": 3, "sha256": "fixture"} for task in tasks},
                     paired_accuracy={task: {"acc": {"n": 3}} for task in tasks})
    receipt.write_text(json.dumps(benchmark))
    assert verified_evaluation(*args) == benchmark
    receipt.write_text(json.dumps(dict(benchmark, default_generation_output_tokens=8)))
    with pytest.raises(ValueError, match="does not match"):
        verified_evaluation(*args)
    for field in ("nanochat", "minimind", "sample_fingerprints", "paired_accuracy"):
        shortened = {key: value for key, value in benchmark[field].items() if key != tasks[-1]}
        receipt.write_text(json.dumps({**benchmark, field: shortened}))
        with pytest.raises(ValueError, match="does not match"):
            verified_evaluation(*args)


def test_minimind_launchers_select_profile_and_resume_without_fresh_options(tmp_path):
    from scripts.minimind_train import stage_command

    env = dict(MINIMIND_PROFILE="zero", MINIMIND_TAG="fixture", NANOCHAT_TRAINING_OPS="")

    def run(stage, *flags):
        child = env.copy()
        argv = stage_command(stage, tmp_path, child, list(flags))
        return {"args": argv, "budget": child.get("NANOCHAT_TRAINING_OPS")}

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
    with pytest.raises(ValueError, match="only one SFT pass"):
        run("sft-second")
    env["MINIMIND_PROFILE"] = "full"
    full = run("base")
    assert json.loads(Path(full["budget"]).read_text())["training_budget"]["max_epoch"] == 2
    assert "--init-model-tag=fixture-sft" in run("sft-second")["args"]


def test_zero_workflow_checks_inputs_and_reuses_final_stages(tmp_path, monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace

    from scripts import minimind_isolation, minimind_train

    workflow = minimind_train.workflow
    base, sft = tmp_path / "pretrain_t2t_mini.jsonl", tmp_path / "sft_t2t_mini.jsonl"
    monkeypatch.setattr(workflow, "resolve_minimind_training_sources",
                        lambda *args, **kwargs: {"base": base, "sft": sft})
    monkeypatch.setattr(workflow, "bind_workflow", lambda *args, **kwargs: None)
    coverage = {"single_turn": {"rows": 1}, "reasoning": {"rows": 1},
                "tools": {"complete_tool_episodes": 1}}
    events = []
    completed = set()
    work = tmp_path / "work"
    work.mkdir()

    def prepared(*args, **kwargs):
        events.append(("verify", args[1]))
        return {"coverage": {"train": coverage}}

    def final(root, stage, tag, tokenizer, **identity):
        if tag not in completed:
            return None
        if stage == "sft":
            assert identity["parent_id"] == "fixture-id"
            assert identity["data_dir"] == work / "sft-isolated"
        return SimpleNamespace(step=2, checkpoint_id=f"{tag}-id", directory=root / tag)

    def subprocess_run(argv, **kwargs):
        module, flags = argv[2], argv[3:]
        events.append((module, *flags))
        if module == "scripts.prepare_minimind":
            Path(flags[flags.index("--output") + 1]).mkdir()
        if module in {"scripts.base_train", "scripts.chat_sft"}:
            tag = next(flag.split("=", 1)[1] for flag in flags if flag.startswith("--model-tag="))
            completed.add(tag)

    monkeypatch.setattr(workflow, "verified_prepared", prepared)
    monkeypatch.setattr(workflow, "final_checkpoint", final)
    monkeypatch.setattr(minimind_isolation, "isolate_sft", lambda _: {
        "coverage": {"train": coverage}, "removed_sample_ids": {"train": [1]},
    })
    monkeypatch.setattr(minimind_train.subprocess, "run", subprocess_run)
    args = Namespace(raw=tmp_path, profile="zero", resume=False, prepare_rlaif=False,
                     prepare_only=False, evaluate=False)
    env = {"MINIMIND_TAG": "fixture"}
    minimind_train.run_locked(args, work, env)
    trainers = [event for event in events if event[0] in {"scripts.base_train", "scripts.chat_sft"}]
    assert [event[0] for event in trainers] == ["scripts.base_train", "scripts.chat_sft"]
    assert events.index(("verify", sft.name)) < events.index(trainers[0])
    assert trainers[1][trainers[1].index("--init-checkpoint-id") + 1] == "fixture-id"
    events.clear()
    args.resume = True
    minimind_train.run_locked(args, work, env)
    assert any(event[0] == "scripts.tok_train" for event in events)
    assert not any(event[0] in {"scripts.base_train", "scripts.chat_sft"} for event in events)
