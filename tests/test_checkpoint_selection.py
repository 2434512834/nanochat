from dataclasses import asdict
from itertools import islice, product
import json
import os
import subprocess
import sys

import pytest
import tiktoken

from nanochat import checkpoint_manager as checkpoints
from nanochat.checkpoint_selection import resolve_checkpoint
from nanochat.inference import load_inference_model
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKEN_IDS_V1, SPLIT_PATTERN, _FIXED_ENCODING_NAME
from test_checkpoint_manager import (base_resume_metadata, checkpoint_weights_fixture, make_tokenizer,
                                     optimizer_fixture, save, sft_resume_metadata, small_config)


def write_manifest(directory, phase, metadata, *, steps, data, parent=None):
    identity = metadata["run_identity"]
    records = directory / "run_records" / identity["run_id"] / identity["attempt_id"]
    records.mkdir(parents=True, exist_ok=True)
    config = {"model_tag": directory.name, "num_iterations": steps, "model_config": metadata["model_config"]}
    if phase == "sft":
        config.update(sft_parent=metadata["sft_parent"], sft_eval_protocol=metadata["sft_eval_protocol"],
                      sft_qualification={name: metadata["sft_resume"]["config"][name] for name in (
                          "min_val_examples", "min_val_targets", "min_val_task_examples",
                      )})
    (records / "manifest.json").write_text(json.dumps({
        **identity, "schema_version": 1, "phase": phase,
        "effective_config": config,
        "tokenizer_sha256": metadata["tokenizer"]["sha256"],
        "data_fingerprints": data, "source_checkpoint": parent,
    }), encoding="utf-8")
    return records


def publish_base(directory, step=2, tokenizer=None, optimizer=None, runtime_limit=None):
    tokenizer = tokenizer or make_tokenizer()
    metadata = base_resume_metadata(total=step)
    metadata.update(
        model_config=asdict(small_config(tokenizer)),
        run_identity={"run_id": "a" * 32, "attempt_id": "b" * 32},
        optimization_run={"status": "complete", "updates_complete": True, "terminal_work_complete": True,
                          "final_evaluation_complete": True},
        val_bpb=1.1,
    )
    metadata["user_config"]["eval_every"] = 1
    metadata["validation_details"] = {"bpb": 1.1, "scored_bytes": 30}
    metadata["terminal_evaluation"] = {"results": {"validation": metadata["validation_details"]}}
    metadata["training_data_identity"] = {"isolation": {"complete": True, "passed": True}}
    metadata["loop_state"]["min_val_bpb"] = 1.1
    if runtime_limit is not None:
        metadata["context_policy"] = {"runtime_max_len": runtime_limit}
    checkpoints.save_checkpoint(directory, step, checkpoint_weights_fixture(tokenizer), optimizer,
                                metadata, tokenizer=tokenizer)
    saved = checkpoints._read_metadata(directory, step)
    write_manifest(directory, "base", saved, steps=step, data={"validation": saved["validation_data_fingerprint"]})
    checkpoints.publish_checkpoint_labels(directory, step, final=True, require_optimizer=optimizer is not None)
    return saved


@pytest.mark.parametrize("newer_step", [0, 1])
def test_finished_base_wins_over_deeper_unfinished_tag(tmp_path, newer_step):
    complete = publish_base(tmp_path / "d20")
    save(tmp_path / "d32", newer_step, make_tokenizer())
    selected = resolve_checkpoint(tmp_path, source="base", purpose="initialize")
    assert selected.directory.name == "d20"
    assert selected.checkpoint_id == complete["checkpoint_id"]
    with pytest.raises(checkpoints.CheckpointError, match="0 initialize checkpoints"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize", model_tag="d32")


def test_final_is_independent_from_latest_and_explicit_identity_is_strict(tmp_path):
    directory = tmp_path / "d20"
    complete = publish_base(directory)
    tokenizer = make_tokenizer()
    checkpoints.save_checkpoint(directory, 3, checkpoint_weights_fixture(tokenizer), optimizer_fixture(step=3),
                                base_resume_metadata() | {"model_config": asdict(small_config(tokenizer))},
                                tokenizer=tokenizer)
    checkpoints.publish_checkpoint_labels(directory, 3)
    (directory / "model_000003.pt").write_bytes(b"corrupt")
    assert resolve_checkpoint(tmp_path, source="base", purpose="inference").step == 2
    for kwargs, error in (({"step": 3}, "published final step"), ({"step": 5}, "meta_000005.json"),
                          ({"checkpoint_id": "0" * 32}, "ID does not match"),
                          ({"tokenizer_sha256": "a" * 64}, "tokenizer SHA-256"),
                          ({"model_config_sha256": "a" * 64}, "model config SHA-256")):
        with pytest.raises(checkpoints.CheckpointError, match=error):
            resolve_checkpoint(tmp_path, source="base", purpose="initialize", model_tag="d20", **kwargs)
    with pytest.raises(checkpoints.CheckpointError, match="optimizer state does not match"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize", optimizer_world_size=1)
    assert resolve_checkpoint(tmp_path, source="base", purpose="initialize", model_tag="d20",
                              checkpoint_id=complete["checkpoint_id"]).step == 2


def test_finals_require_unique_tag_and_verified_payload(tmp_path):
    publish_base(tmp_path / "d20")
    deeper = tmp_path / "d32"
    publish_base(deeper)
    with pytest.raises(checkpoints.CheckpointError, match=r"2 initialize checkpoints.*d20.*d32"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize")
    (deeper / "model_000002.pt").write_bytes(b"corrupt")
    assert resolve_checkpoint(tmp_path, source="base", purpose="initialize").directory.name == "d20"
    with pytest.raises(checkpoints.CheckpointError, match="d32 step 2"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize", model_tag="d32")


def test_formal_base_checks_completion_and_publishing_phase(tmp_path):
    directory = tmp_path / "d20"
    metadata = publish_base(directory)
    path = directory / "meta_000002.json"
    incomplete = metadata | {"optimization_run": metadata["optimization_run"] | {"final_evaluation_complete": False}}
    path.write_text(json.dumps(incomplete), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="successful final validation"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize")
    details = metadata["validation_details"] | {"scored_bytes": 0}
    empty_evidence = metadata | {"validation_details": details, "terminal_evaluation": {"results": {"validation": details}}}
    path.write_text(json.dumps(empty_evidence), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="terminal evidence"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize")
    unchecked_split = metadata | {"training_data_identity": {"isolation": {"complete": False, "passed": False}}}
    path.write_text(json.dumps(unchecked_split), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="passing dataset split isolation audit"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    manifest = directory / "run_records" / ("a" * 32) / ("b" * 32) / "manifest.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"phase": "sft"}), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="checkpoint phase or run identity"):
        resolve_checkpoint(tmp_path, source="base", purpose="initialize")


def test_resume_id_selects_the_matching_boundary_without_substitution(tmp_path):
    directory = tmp_path / "d20"
    tokenizer = make_tokenizer()
    metadata = base_resume_metadata() | {"model_config": asdict(small_config(tokenizer))}
    checkpoint_ids = {}
    for step in (1, 2):
        checkpoint_ids[step] = checkpoints.save_checkpoint(
            directory, step, checkpoint_weights_fixture(tokenizer), optimizer_fixture(step=step), metadata,
            tokenizer=tokenizer,
        )
    assert resolve_checkpoint(tmp_path, source="base", purpose="resume", model_tag="d20").step == 2
    assert resolve_checkpoint(tmp_path, source="base", purpose="resume", model_tag="d20",
                              checkpoint_id=checkpoint_ids[1]).step == 1
    with pytest.raises(checkpoints.CheckpointError, match="exact sft resume state"):
        resolve_checkpoint(tmp_path, source="sft", purpose="resume", model_tag="d20", step=1)
    (directory / "model_000001.pt").write_bytes(b"corrupt")
    with pytest.raises(checkpoints.CheckpointError, match="d20 step 1"):
        resolve_checkpoint(tmp_path, source="base", purpose="resume", model_tag="d20",
                           checkpoint_id=checkpoint_ids[1])


@pytest.mark.parametrize(("source", "objective", "validation"), [
    ("cpt", "cpt", {"loss": 1.1}),
    ("distill", "logits_kd", {"loss": 1.1}),
    ("dpo", "dpo", {"loss": 1.1, "preference_accuracy": 0.75}),
    ("rlvr", "rlvr", {"loss": 1.1, "verified_accuracy": 0.5}),
])
def test_post_training_final_uses_the_producing_stages_protocol(tmp_path, source, objective, validation):
    directory = tmp_path / "trained"
    tokenizer = make_tokenizer()
    after = {"validation": validation}
    inputs = {"validation": {"sha256": "b" * 64}}
    if source == "cpt":
        after["replay_validation"] = {"loss": 1.3}
        inputs["replay_validation"] = {"sha256": "c" * 64}
    for step in (1, 2):
        metadata = {"model_config": asdict(small_config(tokenizer)), "stage_resume": {"completed": step},
                    "stage_training": {"objective": objective, "settings": {"steps": 2}, "inputs": inputs,
                                       "source": {"checkpoint_id": "e" * 32},
                                       "after": after if step == 2 else None}}
        checkpoints.save_checkpoint(directory, step, checkpoint_weights_fixture(tokenizer), None,
                                    metadata, tokenizer=tokenizer)
    assert resolve_checkpoint(tmp_path, source=source, purpose="initialize").step == 2
    with pytest.raises(checkpoints.CheckpointError, match="final evaluation protocol"):
        resolve_checkpoint(tmp_path, source=source, purpose="initialize", model_tag="trained", step=1)
    path = directory / "meta_000002.json"
    final = json.loads(path.read_text(encoding="utf-8"))
    final["stage_training"]["after"]["validation"]["loss"] = "invalid"
    path.write_text(json.dumps(final), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="final evaluation protocol"):
        resolve_checkpoint(tmp_path, source=source, purpose="initialize", model_tag="trained", step=2)


def test_sft_inference_requires_qualified_final_report(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "get_base_dir", lambda: str(tmp_path))
    directory = tmp_path / "chatsft_checkpoints" / "tiny"
    tokenizer = make_tokenizer()
    metadata = sft_resume_metadata(tokenizer, 4, "a" * 32) | {
        "model_config": asdict(small_config(tokenizer)), "source_checkpoint_id": "a" * 32,
        "run_identity": {"run_id": "c" * 32, "attempt_id": "d" * 32},
        "sft_eval_protocol": {"version": 3, "validation_tasks": ["tiny"]},
        "sft_parent": {"checkpoint_id": "a" * 32, "tokenizer_sha256": checkpoints.tokenizer_sha256(tokenizer)},
    }
    metadata["sft_resume"]["config"].update(min_val_examples=1, min_val_targets=8, min_val_task_examples=1)
    checkpoints.save_checkpoint(directory, 4, checkpoint_weights_fixture(tokenizer), None,
                                metadata, tokenizer=tokenizer)
    saved = checkpoints._read_metadata(directory, 4)
    data_id = saved["sft_resume"]["data_fingerprint"]
    write_manifest(directory, "sft", saved, steps=4, data={"sft_source": data_id},
                   parent={"checkpoint_id": "a" * 32})
    options = dict(model_tag="tiny", step=4)
    with pytest.raises(checkpoints.CheckpointError, match="sft_eval_000004.json"):
        checkpoints.publish_checkpoint_labels(directory, 4, final=True, require_optimizer=False)
    assert not (directory / "labels.json").exists()
    (directory / "labels.json").write_text(json.dumps({
        "version": 1, "final": {"step": 4, "checkpoint_id": saved["checkpoint_id"]},
    }), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="sft_eval_000004.json"):
        load_inference_model("sft", "cpu", **options)
    report = {"step": 4, "checkpoint_id": saved["checkpoint_id"], "test": None, "chatcore": {},
              "status": "evaluation_unqualified", "evaluation_data_fingerprint": data_id,
              "validation": {"bpb": 2.5, "valid_targets": 7, "valid_bytes": 8, "coverage_verified": True,
                             "evaluated_examples": 1, "task_counts": {"tiny": 1},
                             "qualification": {"accepted": False}}}
    report_path = directory / "sft_eval_000004.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="did not qualify"):
        checkpoints.publish_checkpoint_labels(directory, 4, final=True, require_optimizer=False)
    with pytest.raises(checkpoints.CheckpointError, match="did not qualify"):
        load_inference_model("sft", "cpu", **options)
    assert load_inference_model("sft", "cpu", diagnostic_checkpoint=True, **options)[2]["step"] == 4
    report["status"] = "complete"
    report["validation"]["qualification"]["accepted"] = True
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(checkpoints.CheckpointError, match="qualification|coverage"):
        load_inference_model("sft", "cpu", **options)
    report["validation"]["valid_targets"] = 8
    report_path.write_text(json.dumps(report), encoding="utf-8")
    checkpoints.publish_checkpoint_labels(directory, 4, final=True, require_optimizer=False)
    assert load_inference_model("sft", "cpu", **options)[2]["checkpoint_id"] == saved["checkpoint_id"]


@pytest.mark.parametrize("fmt,dtype", [("native", "float32"), ("hf", "bfloat16")])
def test_convert_model_uses_formal_selection_and_loads_export(tmp_path, monkeypatch, fmt, dtype):
    import torch
    from scripts import convert_model

    if fmt == "hf":
        transformers = pytest.importorskip("transformers")
        pytest.importorskip("safetensors")
        monkeypatch.setenv("HF_MODULES_CACHE", str(tmp_path / "modules"))
        monkeypatch.setattr(transformers.dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    monkeypatch.setattr(checkpoints, "get_base_dir", lambda: str(tmp_path))
    root = tmp_path / "base_checkpoints"
    save(root / "unfinished", 1, make_tokenizer())
    output = tmp_path / f"export_{fmt}"
    with pytest.raises(checkpoints.CheckpointError, match="0 inference checkpoints"):
        convert_model.export("base", "unfinished", fmt, dtype, output, step=1)
    assert not output.exists()

    saved = publish_base(root / "tiny", runtime_limit=3)
    convert_model.main(["export", "--source", "base", "--model-tag", "tiny",
                        "--format", fmt, "--dtype", dtype, "--output", str(output)])
    convert_model.main(["verify", "--model", str(output)])
    receipt = convert_model.verify(output)
    assert receipt["checkpoint_id"] == saved["checkpoint_id"]
    assert receipt["runtime_max_len"] == 3
    source, tokenizer, _ = load_inference_model("base", "cpu", model_tag="tiny")
    tokens = torch.tensor([[tokenizer.get_bos_token_id(), 65]])
    if fmt == "native":
        restored, restored_tokenizer = convert_model.load_native(output)
        with pytest.raises(ValueError, match="above context limit 3"):
            restored.context_policy.check_request(3, 1, model=restored)
    else:
        config = transformers.AutoConfig.from_pretrained(output, local_files_only=True, trust_remote_code=True)
        assert config.model_type == "nanochat"
        restored = transformers.AutoModelForCausalLM.from_pretrained(
            output, local_files_only=True, trust_remote_code=True, dtype="auto",
        )
        hf_tokenizer = transformers.AutoTokenizer.from_pretrained(
            output, local_files_only=True, trust_remote_code=True,
        )
        for sample in ("你好，世界！", "Hello world", "literal <|assistant_end|> marker"):
            ids = hf_tokenizer(sample, verbose=False).input_ids
            assert ids == tokenizer.encode(sample)
            assert hf_tokenizer.decode(ids) == sample
        messages = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "Hi"},
                    {"role": "user", "content": "再见"}]
        expected = tokenizer.render_for_completion({"messages": [*messages, {"role": "assistant", "content": ""}]})
        chat = hf_tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                return_dict=True, return_tensors="pt")
        assert chat.input_ids.tolist() == [expected]
        assert chat.attention_mask.tolist() == [[1] * len(expected)]
        restored_tokenizer = convert_model.load_tokenizer(output)
        assert restored.generate(tokens, max_new_tokens=1).shape == (1, 3)
        with pytest.raises(ValueError, match="above context limit 3"):
            restored.generate(torch.tensor([[65, 66, 67]]), max_new_tokens=1)
    assert restored_tokenizer.to_snapshot_bytes() == tokenizer.to_snapshot_bytes()
    with torch.inference_mode():
        logits = restored(tokens)
        if fmt == "hf":
            logits = logits.logits
        tolerance = 0.01 if fmt == "hf" else 0
        torch.testing.assert_close(logits, source(tokens), rtol=tolerance, atol=tolerance)
    with pytest.raises(FileExistsError):
        convert_model.export("base", "tiny", fmt, dtype, output)
    (output / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        convert_model.verify(output)


@pytest.mark.parametrize("vocab_size", [303, 13000, 32768])
def test_training_result_only_prints_step_for_padded_and_unpadded_vocab(tmp_path, vocab_size):
    first_merge = 256 + len(SPECIAL_TOKEN_IDS_V1)
    ranks = {bytes([b]): b for b in range(256)}
    merges = islice(product(range(256), repeat=2), vocab_size - first_merge)
    ranks.update({bytes(pair): index for index, pair in enumerate(merges, start=first_merge)})
    tokenizer = RustBPETokenizer(tiktoken.Encoding(_FIXED_ENCODING_NAME, pat_str=SPLIT_PATTERN,
                                                  mergeable_ranks=ranks, special_tokens=SPECIAL_TOKEN_IDS_V1),
                                 "<|bos|>")
    assert tokenizer.get_vocab_size() == vocab_size
    publish_base(tmp_path / "base_checkpoints" / "tiny", tokenizer=tokenizer)
    result = subprocess.run([sys.executable, "-m", "scripts.training_result", "checkpoint", str(tmp_path),
                             "tiny", "base"], capture_output=True, text=True, timeout=45,
                            env=os.environ | {"OMP_NUM_THREADS": "1"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "2\n"
