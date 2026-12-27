"""Process admission, rejection sampling and consumption of the offline text views."""
import json
import subprocess
import sys

import pytest

from data.arithmetic_corpus import make_case
from data.reasoning_corpus import teacher_completion
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.teacher_targets import grade
from scripts import qwen4_teacher as teacher


def write(path, rows):
    path.write_bytes(b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows))


def attempt(row, response, reason="stop"):
    return dict(sample_id=row["sample_id"], prompt=row["prompt"], model=teacher.COMPACT,
                response=response, finish_reason=reason)


def payment(split, first):
    total = first + 4
    value = total * 5 - 2
    row = dict(split=split, sample_id=f"steps-{split}", stage="post_training", match="steps",
               facts=dict(first_quantity=first, second_quantity=4, unit_price=5, discount=2),
               goal=dict(kind="net_payment", unit="元"), answer=f"{value}元",
               prompt=f"先买{first}支，再买4支，每支5元，减免2元，实际支付多少元？请分步求解。")
    steps = [
        dict(id="s1", op="add", inputs=["fact:first_quantity", "fact:second_quantity"], result=total),
        dict(id="s2", op="mul", inputs=["step:s1", "fact:unit_price"], result=total * 5),
        dict(id="s3", op="sub", inputs=["step:s2", "fact:discount"], result=value),
    ]
    reply = "【推导】\n" + "\n".join(map(json.dumps, steps)) + "\n【答案】\n" + row["answer"]
    wrong = reply.replace(f'"result": {total * 5}', '"result": 30')
    return row, wrong, reply


def examples():
    rows, candidates = [], []
    for split, first in (("train", 3), ("validation", 7)):
        row, draft, good = payment(split, first)
        rows.append(row)
        candidates.extend([attempt(row, draft), attempt(row, good, "length"), attempt(row, good), attempt(row, good)])
        for stage in ("knowledge", "sft"):
            name = f"{stage}-{split}"
            row = dict(sample_id=name, split=split, stage=stage, prompt=f"{name} 的编号是什么？", answer=name)
            rows.append(row)
            candidates.append(attempt(row, name))
    return rows, candidates


def test_correct_last_line_cannot_hide_a_bad_step():
    row, draft, good = payment("train", 3)
    assert teacher.accepted(row, good)
    for invalid in [draft, "33元", "【拆解】\n忽略题目\n" + good, good.replace("step:s1", "step:s3"),
                    good.replace('"result": 7', '"result": 7, "result": 7'),
                    good.replace("【答案】", '【校验】\n{"ref":"step:s3","value":34}\n【答案】')]:
        assert not teacher.accepted(row, invalid)
    result = grade(row, draft)
    assert result["final_answer_correct"] and result["first_error_step"] == "s2"
    assert result["reason_code"] == "wrong_step_result"


@pytest.mark.parametrize("arm", ["B", "C"])
def test_arithmetic_teacher_uses_the_existing_signed_derivation(arm):
    case = make_case(("addition", 8, -5), arm, "train")
    row = dict(match="steps", answer=case["answer"], facts=case["facts"], arithmetic_arm=arm,
               goal=dict(kind="arithmetic", operation="addition"))
    reply = teacher_completion(case)
    assert teacher.accepted(row, reply)
    assert not teacher.accepted(row, reply.replace('"result":8', '"result":9', 1))


def test_offline_cli_and_training_views(tmp_path):
    from scripts.reward_train import examples as reward_examples
    from test_checkpoint_manager import make_tokenizer

    prompts, responses, output = tmp_path / "prompts", tmp_path / "responses", tmp_path / "pack"
    rows, candidates = examples()
    write(prompts, rows)
    write(responses, candidates)
    run = subprocess.run([sys.executable, "-m", "scripts.qwen4_teacher", "--prompts", str(prompts),
                          "--responses", str(responses), "--output", str(output)],
                         check=True, capture_output=True, timeout=60)
    report = json.loads(run.stdout)
    assert report["source"] == "offline" and report == teacher.check_pack(output)
    assert report["rejected"] == [] and report["train"]["count"] == report["validation"]["count"] == 3
    audit = list(teacher.records(output / "audit.jsonl"))
    assert len(audit) == len(candidates)
    assert [r["selected"] for r in audit[:4]] == [False, False, True, False]
    assert audit[0]["first_error_step"] == "s2" and audit[1]["reason_code"] == "incomplete"
    tok = make_tokenizer()
    teacher.check_student_inputs(dict(qwen4_teacher=dict(directory=output), args=["--max-seq-len=4096"]), tok)
    for split in teacher.SPLITS:
        positive, negative = teacher.records(output / "process" / f"{split}.jsonl")
        assert positive["labels"] == [1, 1, 1] and negative["labels"] == [1, 0]
        assert [y for _, y in reward_examples(negative, "process")] == [1, 0]
        pair, = teacher.records(output / "dpo" / f"{split}.jsonl")
        revision, = teacher.records(output / "correction" / f"{split}.jsonl")
        assert pair["chosen"] == revision["response"] and pair["chosen"] != pair["rejected"]
        assert "第2步" in revision["prompt"] and '"id": "s3"' not in revision["prompt"]
        for view, mode in (("cpt", "cpt"), ("sft", "distill"), ("correction", "distill"), ("dpo", "dpo")):
            record, = teacher.records(output / view / f"{split}.jsonl")
            encoded, = encode_row(record, mode, tok, 4096, validation=split == "validation")
            assert len(encoded) == (2 if mode == "dpo" else 1)
            for _, labels in encoded:
                assert any(y != -100 for y in labels)
                if mode != "cpt":
                    assert labels[0] == -100
    (output / "process/train.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="data changed"):
        teacher.check_pack(output)


@pytest.mark.parametrize("fault", ["missing", "model", "prompt", "nonfinite", "duplicate", "surrogate",
                                   "wrong_answer", "legacy", "all_bad", "leakage", "bad_facts"])
def test_offline_refusals_are_atomic(tmp_path, monkeypatch, fault):
    def fail(*args):
        pytest.fail("offline input contacted a teacher")

    monkeypatch.setattr(teacher, "api", fail)
    prompts, responses, output = tmp_path / "prompts", tmp_path / "responses", tmp_path / "pack"
    rows, candidates = examples()
    if fault == "missing":
        candidates.pop()
    elif fault in ("model", "prompt"):
        candidates[0][fault] = "unrelated"
    elif fault == "wrong_answer":
        rows[0]["answer"] = "0元"
    elif fault == "legacy":
        rows[1]["match"] = "last_line"
    elif fault == "bad_facts":
        rows[0]["facts"]["first_quantity"] = True
    elif fault == "all_bad":
        for candidate in candidates:
            candidate["finish_reason"] = "length"
    elif fault == "leakage":
        rows[3].update(facts=rows[0]["facts"], answer=rows[0]["answer"])
    write(prompts, rows)
    write(responses, candidates)
    if fault in ("nonfinite", "duplicate", "surrogate"):
        raw = {"nonfinite": b'{"x":1e999}', "duplicate": b'{"a":1,"a":1}',
               "surrogate": b'{"sample_id":"\\ud800"}'}[fault]
        responses.write_bytes(responses.read_bytes() + raw + b"\n")
    with pytest.raises(ValueError):
        teacher.produce(prompts, output, responses=responses)
    assert not output.exists()


def test_loopback_does_not_send_trusted_answers_and_rechecks_source(tmp_path, monkeypatch):
    prompts, output = tmp_path / "prompts", tmp_path / "pack"
    rows, candidates = examples()
    write(prompts, rows)
    replies = {item["prompt"]: item["response"] for item in candidates}

    def api(port, windows, body=None):
        if body is None:
            return {"data": [{"id": teacher.COMPACT}]}
        message, = body["messages"]
        assert message == {"role": "user", "content": message["content"]}
        prompts.write_bytes(b"")
        return {"model": teacher.COMPACT, "choices": [{"finish_reason": "stop",
                "message": {"role": "assistant", "content": replies[message["content"]]}}]}

    monkeypatch.setattr(teacher, "api", api)
    with pytest.raises(ValueError, match="source changed"):
        teacher.produce(prompts, output)
    assert not output.exists()
