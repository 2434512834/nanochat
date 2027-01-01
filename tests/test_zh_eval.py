"""Offline fixtures for the curriculum evaluator. No model or external tools needed."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from data.zh_skills.curriculum import generate_group
from eval.zh_generation import check_environment, evaluate_episode, validate_demonstration
from eval.zh_scoring import UNVERIFIED, compare_reports, load_rows, score_turn, summarize
from nanochat.context_policy import ContextPolicy
from nanochat.engine import GenerationStep
from scripts import zh_eval, zh_matrix


def _write(tmp_path, rows):
    path = tmp_path/"dev.jsonl"
    payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def _args(**overrides):
    options = dict(seed=42, max_new_tokens=256, mode="free", control="off", history="self",
                   candidates=1, refinements=1, max_tool_calls=8, sandbox_code=False)
    return SimpleNamespace(**{**options, **overrides})


def _message(role, content):
    return dict(role=role, content=content)


class _Tokens:
    def render_for_completion(self, conversation, max_tokens=None):
        return [1, *map(ord, "|".join(m["content"] for m in conversation["messages"][:-1]))]

    def get_bos_token_id(self):
        return 1

    def encode_special(self, name):
        assert name == "<|assistant_end|>"
        return 2

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _Engine:
    tokenizer = _Tokens()
    model = object()
    context_policy = ContextPolicy(4096, None, 4096)

    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.prompts = []
        self.controls = []

    def generate_steps(self, tokens, **options):
        assert options["enable_tools"] is False
        self.prompts.append(self.tokenizer.decode(tokens))
        self.controls.append(options.get("control_level"))
        generated = list(map(ord, next(self.outputs))) + [2]
        assert len(generated) <= options["max_tokens"]
        for index, token in enumerate(generated, 1):
            stop = "eos" if token == 2 else None
            yield GenerationStep([token], [1], [True], [not stop], [stop], [index])


def _generation(text, finish="eos"):
    return dict(completion=text, finish_reason=finish)


def test_pinned_groups_and_invalid_inputs(tmp_path):
    rows = generate_group("binding", "dev", 0)
    assert load_rows(*_write(tmp_path, rows)) == rows
    with pytest.raises(ValueError, match="SHA256"):
        load_rows(tmp_path/"dev.jsonl", "0"*64)
    for invalid in (rows[:2], [*rows, rows[0]], [dict(row, split="train") for row in rows]):
        with pytest.raises(ValueError):
            load_rows(*_write(tmp_path, invalid))


def test_binding_requires_joint_success_and_eos():
    rows = generate_group("binding", "dev", 4)
    initial = rows[0]["messages"][-1]["content"]
    engine = _Engine(initial, initial, initial)
    items = [evaluate_episode(r, engine, _args())[0] for r in rows]
    pairs = summarize(items)["pairs"]
    assert pairs["counterfactual_consistency"]["rate"] == 0
    assert pairs["paraphrase_consistency"]["rate"] == 1
    assert not score_turn(rows[0], initial, _generation(initial, "length"))["correct"]


def test_realized_history_and_gold_control_are_separate():
    row = generate_group("memory", "dev", 1)[0]
    reference = row["messages"][1]["content"]
    row["messages"] = row["messages"][:4]
    output = row["messages"][-1]["content"]
    engine = _Engine("上轮出错", output)
    items = evaluate_episode(row, engine, _args())
    assert engine.prompts[1] == engine.prompts[0] + "上轮出错" + chr(2) + row["messages"][2]["content"]
    assert items[1]["prompt_messages"][1]["content"] == "上轮出错"
    scores = summarize(items)["dialogue"]
    assert scores["first_error_turn"] == {row["id"]: 1}
    assert scores["episode_success"]["rate"] == 0
    assert scores["multi_turn"]["rate"] == .5
    gold = _Engine("上轮出错", output)
    evaluate_episode(row, gold, _args(history="gold"))
    assert reference in gold.prompts[1] and "上轮出错" not in gold.prompts[1]


def test_search_budget_rejection_and_reference_isolation():
    row = generate_group("text", "dev", 0)[0]
    row["messages"] = [_message("user", "请计算 7 + 2"), _message("assistant", "9")]
    engine = _Engine("8", "9")
    item, = evaluate_episode(row, engine, _args(mode="verified"))
    assert len(engine.prompts) == 2 and "9" not in engine.prompts[1]
    summary = summarize([item])["revision"]
    assert summary["fixed"] == summary["net_gain"] == 1
    assert summary["extra_generated_tokens"] == 2
    rejected, = evaluate_episode(row, _Engine("8", "7"), _args(mode="verified"))
    assert rejected["completion"] == "" and rejected["finish_reason"] == "rejected"
    assert not rejected["correct"]


def test_verified_search_does_not_accept_a_distractor_or_consult_the_reference():
    row, = generate_group("reliability", "dev", 0)
    row["messages"][0]["content"] = (
        "[A] 甲今天登记了3本书。\n[B] 乙今天登记了7本书。\n问甲登记了多少本？\n"
        "只给JSON对象。answer 是数字字符串，evidence 是依据数组，confidence 是把握度。")
    wrong = '{"answer":"7","evidence":["B"],"confidence":1}'
    right = '{"answer":"3","evidence":["A"],"confidence":1}'
    row["messages"][1]["content"] = right
    engine = _Engine(wrong, right)
    item, = evaluate_episode(row, engine, _args(mode="verified"))
    assert item["completion"] == right and item["correct"] and not item["first_correct"]
    assert "检查反馈" in engine.prompts[1] and right not in engine.prompts[1]
    assert item["search"]["verified"] and item["search"]["stop"] == "verified"
    assert summarize([item])["verification"] == dict(
        turns=1, accepted=1, rejected=0, attempts=dict(failed=1, passed=1),
        coverage=dict(n=1, rate=1), accepted_accuracy=dict(n=1, rate=1),
        accepted_errors=0, rejected_correct_first=0)
    # A deliberately inconsistent scoring fixture must change only post-generation metrics.
    row["messages"][1]["content"] = wrong
    other = _Engine(wrong, right)
    mismatched, = evaluate_episode(row, other, _args(mode="verified"))
    assert other.prompts == engine.prompts and item["search"] == mismatched["search"]
    assert summarize([mismatched])["verification"]["accepted_errors"] == 1
    rejected, = evaluate_episode(row, _Engine(wrong, wrong), _args(mode="verified"))
    metrics = summarize([rejected])["verification"]
    assert rejected["finish_reason"] == "rejected" and not rejected["search"]["verified"]
    assert metrics["rejected_correct_first"] == 1 and metrics["accepted_accuracy"]["rate"] == UNVERIFIED
    unchecked, = evaluate_episode(row, _Engine(wrong), _args(mode="rerank", refinements=0))
    assert unchecked["completion"] == wrong and summarize([unchecked])["verification"]["turns"] == 0


def test_reasoning_scores_answer_steps_and_support_independently():
    row = generate_group("reasoning", "dev", 2)[0]
    answer = row["messages"][-1]["content"]
    bad = json.loads(answer)
    bad["steps"][0] = "错误"
    scored = score_turn(row, answer, _generation(json.dumps(bad)))
    assert scored["format_valid"] and scored["answer_correct"] and scored["evidence_correct"]
    assert not scored["steps_correct"] and scored["first_invalid_step"] == 1 and not scored["correct"]
    bad = json.loads(answer)
    bad["evidence"] = []
    scored = score_turn(row, answer, _generation(json.dumps(bad)))
    assert scored["steps_correct"] and not scored["evidence_correct"] and not scored["correct"]


def test_reliability_calibration_and_refusal_denominators():
    rows = [generate_group("reliability", "test", i)[0] for i in (0, 1)]
    engine = _Engine(json.dumps(dict(answer="资料不足", confidence=.75, evidence=[])),
                     json.dumps(dict(answer="987654", confidence=.25, evidence=[])))
    items = [evaluate_episode(row, engine, _args())[0] for row in rows]
    report = summarize(items)
    assert report["calibration"] == {"n": 2, "brier": .0625, "ece": .25}
    assert report["reliability"]["wrong_refusal"] == 1
    assert report["reliability"]["unsupported_answer"] == 1
    for invalid in ('{"answer":"0","answer":"1"}', '{"confidence":NaN}', '{"confidence":1e999}',
                    '{"answer":"x","evidence":[],"confidence":true}', '{"answer":"\\udfff"}'):
        result = score_turn(rows[0], rows[0]["messages"][-1]["content"], _generation(invalid))
        assert not result["correct"] and not result["format_valid"]


def test_reviewable_outputs_do_not_inflate_scores():
    rows = generate_group("style", "dev", 1)
    engine = _Engine(*(r["messages"][-1]["content"] for r in rows))
    items = [evaluate_episode(row, engine, _args(control="auto"))[0] for row in rows]
    item = items[2]
    assert engine.controls == [0, 1, 2, 3, None] and item["correct"] is None
    assert item["subject_retained"] and item["numbers_retained"] and item["length_compliant"]
    summary = summarize(items)
    assert summary["rates"]["accuracy"]["rate"] == UNVERIFIED
    assert summary["compression"]["strictly_shorter"]["rate"] == 1


def test_tool_budget_permission_and_observations():
    row = generate_group("tool", "dev", 3)[0]  # missing file, then fallback
    validate_demonstration(row)
    calls = [m["content"] for m in row["messages"][1::2]]
    item, = evaluate_episode(row, _Engine(*calls), _args(mode="tool"))
    assert item["correct"] and item["tool_calls"] == 3
    assert not json.loads(item["tool_trace"][0]["observation"])["ok"]
    forbidden = '{"tool":"write","path":"a","text":"bad"}'
    blocked, = evaluate_episode(row, _Engine(forbidden), _args(mode="tool", max_tool_calls=1))
    assert not blocked["tool_success"] and not blocked["format_valid"]
    with pytest.raises(ValueError, match="read-only"):
        check_environment(dict(row["environment"], tools=["python"]))
    with pytest.raises(ValueError):
        evaluate_episode(row, _Engine(), _args(mode="tool", history="gold"))


def test_baseline_and_non_overwriting_publish(tmp_path):
    def report(decisions, identity="same"):
        return dict(model=dict(checkpoint_id="model"), protocol=dict(protocol_sha256=identity,
                    checkpoint_id="model"), items=[dict(id=str(i), correct=x) for i, x in enumerate(decisions)])
    old = report([True, False, None])
    new = report([False, True, None])
    comparison = compare_reports(old, new)
    assert comparison["regression_rate"] == {"n": 1, "rate": 1}
    assert comparison["recovered_ids"] == ["1"]
    with pytest.raises(ValueError, match="protocol"):
        compare_reports(old, report([True], "other"))
    path = tmp_path/"report.json"
    zh_eval.publish(path, old)
    with pytest.raises(FileExistsError):
        zh_eval.publish(path, new)
    assert json.loads(path.read_bytes()) == old


def test_matrix_non_overlapping_jobs_and_seed_scope(tmp_path):
    args = SimpleNamespace(data_dir=tmp_path, output_dir=tmp_path/"reports", checkpoint_dir=tmp_path,
                           step=7, device_type="cpu", attention_backend="sdpa", control_ablation=True,
                           baseline_dir=None, sandbox_code=False)
    config = json.loads((zh_eval.ROOT/"configs/training/zh_eval.json").read_bytes())
    jobs = zh_matrix.plan(args, config)
    assert len({job.output for job in jobs}) == len(jobs)
    assert {j.seed for j in jobs if j.mode == "free"} == {config["seeds"][0]}
    assert {j.seed for j in jobs if j.mode == "rerank"} == set(config["seeds"])
    assert {j.control for j in jobs if j.tasks == ["style"]} == {"auto", "off"}
    with pytest.raises(ValueError):
        zh_matrix.plan(args, dict(config, jobs=config["jobs"]*2))


def test_manifest_and_mode_do_not_mix_private_observations(tmp_path):
    from data.zh_skills.publish import FORMAT, VERSION
    rows = [*generate_group("tool", "dev", 0), *generate_group("tool", "dev", 4)]
    suite, digest = _write(tmp_path, rows)
    manifest = dict(format=FORMAT, version=VERSION, counts={suite.name: len(rows)}, files={suite.name: digest})
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf8")
    opts = _args(suite=suite, suite_sha256=None, tasks=["tool"])
    selected, details = zh_eval.suite_for(opts)
    assert [r["skill"] for r in selected] == ["missing"]
    assert details["excluded_by_mode"] == 1
    opts.mode = "tool"
    selected, _ = zh_eval.suite_for(opts)
    assert [r["skill"] for r in selected] == ["directory"]
    manifest["counts"][suite.name] += 1
    path.write_text(json.dumps(manifest), encoding="utf8")
    with pytest.raises(ValueError, match="manifest"):
        zh_eval.suite_for(opts)


def test_context_budget_reserves_turn_end_before_generation():
    row = generate_group("memory", "dev", 0)[0]
    engine = _Engine()
    prompt = engine.tokenizer.render_for_completion({"messages": row["messages"][:2]})
    engine.context_policy = ContextPolicy(len(prompt)+16, None, len(prompt)+16)
    with pytest.raises(ValueError, match="above context limit"):
        evaluate_episode(row, engine, _args(max_new_tokens=16))
    assert not engine.prompts
