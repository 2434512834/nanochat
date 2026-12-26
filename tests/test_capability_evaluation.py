import pytest
from types import SimpleNamespace

from eval.capability_evaluation import compare, evaluate, score_text
from nanochat.agent.inference import ModelResponder
from nanochat.training_ops.learning import diagnose
from tokenizer_test_helpers import make_tokenizer


def test_malformed_json_wrong_type_and_numeric_boundary():
    assert score_text(dict(rubric="fields", answer={"x": 1}), '{"x":true}') == 0
    assert score_text(dict(rubric="json", answer={"x": 1}), '{"x":2,"x":1}') == 0
    assert score_text(dict(rubric="numeric", answer="1.23", atol="0.01"), "1.24") == 1
    assert score_text(dict(rubric="numeric", answer="1.23"), "NaN") == 0
    assert score_text(dict(rubric="set", answer=["乙", "甲"]), '["甲","乙"]') == 1
    assert score_text(dict(rubric="human"), "回答") is None


def test_unfinished_answer_and_missing_record():
    case = dict(id="1", split="dev", task="copy", rubric="exact", answer="春",
                messages=[dict(role="user", content="复制春")])
    options = dict(stage="sft", checkpoint_id="c", suite_sha256="s")
    cfg = dict(stages=["sft"], tasks=["copy"])
    with pytest.raises(ValueError):
        evaluate([case], cfg, predictions={}, **options)
    report = evaluate([case], cfg, predictions={"1": dict(text="春", finish_reason="length")}, **options)
    row = report["groups"][0]
    assert row["mean_score"] == 1 and row["complete_answer_score"] == 0
    with pytest.raises(ValueError):
        compare(report, dict(report, split="test"))


@pytest.mark.parametrize("eos,expected", [(True, 1.0), (False, 0.0)])
def test_rl_eval_counts_eos_after_removing_it_from_answer_text(eos, expected):
    tokenizer = make_tokenizer()
    answer = "春"
    tokens = tokenizer.encode(answer)
    if eos:
        tokens.append(tokenizer.encode_special("<|assistant_end|>"))
    model = SimpleNamespace(
        context_policy=SimpleNamespace(runtime_max_len=64),
        generate=lambda prefix, budget, **kwargs: iter(tokens[:budget]),
    )
    responder = ModelResponder(model, tokenizer, "checkpoint", reply_budget=len(tokens))
    case = dict(id="1", split="dev", task="copy", rubric="exact", answer=answer,
                messages=[dict(role="user", content="复制春")])
    report = evaluate([case], dict(stages=["rl"], tasks=["copy"]), stage="rl",
                      checkpoint_id="checkpoint", suite_sha256="suite", responder=responder)

    assert responder.last["raw_text"] == answer
    row, = report["groups"]
    assert row["mean_score"] == 1.0
    assert row["normal_stop_rate"] == expected
    assert row["truncation_rate"] == 1.0 - expected
    assert row["complete_answer_score"] == expected


def test_diagnosis_is_not_a_gate():
    def point(phase, step):
        metrics = dict(content_loss=3-step, content_accuracy=.2, eos_accuracy=.5+step*.1)
        group = dict(task="math", slice="standard", metric="exact", unique_inputs=5, samples=5,
                     unique_answers=1, dominant_answer_share=1., complete_answer_score=.2)
        report = dict(groups=[group], split="dev", mode="model", protocol="p",
                      suite_sha256="s", checkpoint_id=phase)
        return dict(phase=phase, step=step, checkpoint_id=phase, evaluations=[report],
                    teacher_forcing_by_task={"math": metrics})
    result = diagnose([point("before", 0), point("after", 1)],
                      dict(gap=.1, min_change=.01, min_inputs=3, dominant_share=.8))
    assert {r["signal"] for r in result["signals"]} >= {
        "constant_answer", "loss_down_without_answer_gain", "eos_only_gain"}
    assert not result["control_allowed"]
