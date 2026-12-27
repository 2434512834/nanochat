"""Offline transport and provenance tests plus actual captured teacher samples."""
import json

import pytest

from nanochat.training_routes.encoding import encode_row
from scripts import launch_text, qwen4_teacher as teacher, training_cycle
from test_checkpoint_manager import make_tokenizer


def prompts(path):
    rows = [dict(prompt="question " + str(i), sample_id=str(i), answer=str(i),
                 split="train" if i < 3 else "validation") for i in range(4)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def test_local_teacher_verified_publication_and_reuse(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "pack"
    rows = prompts(source)
    calls = []

    def api(port, windows, body=None):
        if body is None:
            return {"data": [{"id": teacher.COMPACT}]}
        idx = len(calls)
        assert body["messages"] == [{"role": "user", "content": rows[idx]["prompt"]}]
        calls.append(body)
        return {"model": teacher.COMPACT, "choices": [{
            "finish_reason": "length" if idx == 1 else "stop",
            "message": {"role": "assistant", "content": "wrong" if idx == 2 else str(idx)}}]}

    monkeypatch.setattr(teacher, "api", api)
    report = teacher.produce(source, output)
    assert report["rejected"] == ["1", "2"] and len(calls) == 4
    assert report == teacher.check_pack(output)
    original = (output / "prompts.jsonl").read_bytes()
    (output / "prompts.jsonl").write_bytes(original + b" ")
    with pytest.raises(ValueError, match="prompt source changed"):
        teacher.check_pack(output)
    (output / "prompts.jsonl").write_bytes(original)
    with pytest.raises(FileExistsError):
        teacher.produce(source, output)
    (output / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="changed"):
        teacher.check_pack(output)


@pytest.mark.parametrize("key,value", [("split", "test"), ("prompt", "question 0"), ("sample_id", "0")])
def test_bad_sources_never_reach_teacher(tmp_path, monkeypatch, key, value):
    source, output = tmp_path / "source", tmp_path / "pack"
    rows = prompts(source)
    rows[-1][key] = value
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(teacher, "api", lambda *a: pytest.fail("unexpected generation"))
    with pytest.raises(ValueError):
        teacher.produce(source, output)
    assert not output.exists()


def test_wrong_identity_keeps_no_output(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "pack"
    prompts(source)
    monkeypatch.setattr(teacher, "api", lambda *a: {"data": [{"id": "another-model"}]})
    with pytest.raises(ValueError, match="does not list"):
        teacher.produce(source, output)
    assert not output.exists()


@pytest.mark.parametrize("family", ["rtx", "a800", "a100"])
def test_default_teacher_order_and_manifest(family, capsys):
    launch_text.main([family, "--plan"])
    plan = json.loads(capsys.readouterr().out)
    stages = plan["stages"]
    modes = [stage["mode"] for stage in stages]
    i = modes.index("distill")
    assert modes[i - 1:i + 2] == ["cold_start", "distill", "joint"]
    training_cycle.check_teacher_inputs(stages)
    meta = stages[i]["qwen4_teacher"]["manifest"]
    assert meta["model"] == teacher.MODEL and stages[i]["steps"] == meta["train"]["count"]
    assert stages[i]["processes"] == 1 and "--teacher-dir" not in " ".join(stages[i]["args"])
    assert "--max-seq-len=4096" in stages[i]["args"]
    teacher.check_student_inputs(stages[i], make_tokenizer())
    with pytest.raises(ValueError, match="Qwen4 train sample.*exceeds"):
        teacher.check_student_inputs(dict(stages[i], args=["--max-seq-len=8"]), make_tokenizer())
    stages[i]["qwen4_teacher"]["manifest"]["max_tokens"] += 1
    with pytest.raises(ValueError, match="identity or manifest"):
        training_cycle.check_teacher_inputs(stages)


def test_actual_qwen4_answers_are_retokenized_and_prompt_is_masked():
    tokenizer = make_tokenizer()
    root = teacher.PACK
    prompts_path = root.parent / "qwen4_prompts.jsonl"
    meta = teacher.check_pack(root)
    assert teacher.sha256(prompts_path.read_bytes()).hexdigest() == meta["prompt_sha256"]
    originals = {r["sample_id"]: r for r in teacher.records(prompts_path)}
    for split in teacher.SPLITS:
        for row in teacher.records(root / f"{split}.jsonl"):
            source = originals.pop(row["sample_id"])
            assert all(row[k] == v for k, v in source.items())
            example, = encode_row(row, "distill", tokenizer, 4096, validation=split == "validation")
            ids, targets = example[0]
            assert targets[0] == -100 and len(ids) == len(targets)
            assert [t for t in targets if t != -100] == [
                *tokenizer.encode(row["response"]), tokenizer.encode_special("<|assistant_end|>")]
    assert sorted(originals) == sorted(meta["rejected"])


def test_opt_out_and_custom_teacher_steps(capsys):
    launch_text.main(["a100", "--plan", "--no-teacher"])
    assert "distill" not in [s["mode"] for s in json.loads(capsys.readouterr().out)["stages"]]
    launch_text.main(["rtx", "--plan", "--teacher-steps", "2"])
    plan = json.loads(capsys.readouterr().out)
    assert next(s["steps"] for s in plan["stages"] if s["mode"] == "distill") == 2
    with pytest.raises(SystemExit):
        launch_text.main(["rtx", "--plan", "--no-teacher", "--teacher-steps", "2"])
