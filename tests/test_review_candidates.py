"""Synthetic inputs only. Do not read the real review pool or run tools/training."""

import json
from pathlib import Path
import sqlite3

import pytest

from data.parquet.quality import sha256_file
from data.review_candidates import Reject, convert, prompts
from nanochat.chat_protocol import render_supervised_conversation
from nanochat.local_recipe import replay
from nanochat.reasoning.protocol import MODE_INSTRUCTIONS, REGION_IDS
from nanochat.tokenizer import SPECIAL_TOKEN_IDS_V1
from nanochat.training_ops.quality_index import QualityIndex
from nanochat.training_ops.quality_rules import configuration
from scripts.convert_candidates import _group, _index_questions, export, freeze, main, scan


class Tokenizer:
    """Count UTF-8 bytes with the repository's actual marker IDs."""
    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode(errors="replace")

    def decode_single_token_bytes(self, token):
        return bytes([token])

    def encode_special(self, name):
        return SPECIAL_TOKEN_IDS_V1[name]

    def get_bos_token_id(self):
        return self.encode_special("<|bos|>")

    def get_vocab_size(self):
        return 13000

    def to_snapshot_bytes(self):
        return b"test-only"


TOK = Tokenizer()


def _adapt(row, kind="reasoning", **options):
    return convert(row, kind, TOK, **dict(dict(quality=configuration({}), max_seq_len=4096,
                                               min_reasoning_chars=2), **options))


def _reason(question="请计算 2+3=?", answer="5"):
    return dict(conversations=[dict(role="user", content=question, reasoning_content=""),
                               dict(role="assistant", reasoning_content="先将两个数量相加。", content=answer)])


def _tool():
    schema = dict(type="object", properties={"city": dict(type="string")}, required=["city"],
                  additionalProperties=False)
    tools = [dict(type="function", function=dict(name="weather", parameters=schema))]
    calls = [dict(id=n, type="function", function=dict(name="weather", arguments=json.dumps(dict(city=city))))
             for n, city in [("a", "上海"), ("b", "南京")]]
    return dict(conversations=[
        dict(role="system", tools=json.dumps(tools), content="按实际记录回答。"),
        dict(role="user", content="两个城市的天气怎样？"),
        dict(role="assistant", tool_calls=json.dumps(calls), content=""),
        dict(role="tool", name="weather", tool_call_id="b", content="第二个城市晴"),
        dict(role="tool", tool_call_id="a", content="第一个城市阴"),
        dict(role="assistant", content="上海阴，南京晴。")])


def test_structured_steps_keep_every_turn_and_reject_wrong_or_truncated_labels():
    row = _reason()
    row["conversations"].extend([dict(role="user", content="继续"), dict(role="assistant", content="好的")])
    out = _adapt(row)
    assert list(prompts(out)) == ["请计算 2+3=?", "继续"]
    assert out["messages"][0]["content"].endswith(MODE_INSTRUCTIONS["steps"])
    assert out["checks"] == dict(reasoning_turns=1, integer_answers_checked=1, process="unverified")
    assert out["semantic_status"] == "unverified"
    _, _, regions = render_supervised_conversation(TOK, out)
    assert {REGION_IDS[k] for k in ("reasoning", "answer", "end", "general")} <= set(regions)
    assert _adapt(row, max_seq_len=out["inputs"]) == out
    with pytest.raises(Reject, match="overlong"):
        _adapt(row, max_seq_len=out["inputs"]-1)
    with pytest.raises(Reject, match="wrong_integer_answer"):
        _adapt(_reason(answer="7"))


@pytest.mark.parametrize("question,answer", [
    ("请计算 7 乘以 6", "42"), ("请计算 42 ÷ 7", "6"), ("求值(3+4)*8", "56"),
])
def test_integer_check_uses_the_whole_question(question, answer):
    assert _adapt(_reason(question, answer))["checks"]["integer_answers_checked"] == 1
    with pytest.raises(Reject, match="wrong_integer_answer"):
        _adapt(_reason(question, "0"))
    for unsupported in ("回答中包含 42 ÷ 7", "3 ÷ 0", "3 ÷ 2"):
        assert _adapt(_reason(unsupported, "6"))["checks"]["integer_answers_checked"] == 0


@pytest.mark.parametrize("reason,code", [
    (" ", "invalid_reasoning_section"), ("【答案】\n7", "invalid_reasoning_section"),
    ("", "missing_reasoning"), (None, "misplaced_reasoning"), ("\udfff", "invalid_unicode")])
def test_reasoning_rejections(reason, code):
    row = _reason()
    row["conversations"][-1]["reasoning_content"] = reason
    with pytest.raises(Reject, match=code):
        _adapt(row)


def test_parallel_observations_bind_by_id_and_never_enter_targets():
    row = _adapt(_tool(), "tools")
    assert list(prompts(row)) == ["两个城市的天气怎样？"]
    action, observation, finish = [json.loads(m["content"]) for m in row["messages"][-3:]]
    assert action["calls"][0] == {"tool": "weather", "city": "上海"}
    assert observation == {"observation": ["第一个城市阴", "第二个城市晴"]}
    assert finish == {"tool": "finish", "answer": "上海阴，南京晴。"}
    ids, mask, _ = render_supervised_conversation(TOK, row)
    target = bytes(i for i, keep in zip(ids, mask) if keep and i < 256).decode()
    assert "第一个城市阴" not in target and "第二个城市晴" not in target
    assert "weather" in target and "finish" in target


@pytest.mark.parametrize("field", ["function_call", "tool_calls", "tag"])
def test_single_calls_with_no_provider_id(field):
    row = _tool()
    turns = row["conversations"]
    call = dict(name="weather", arguments=dict(city="上海"))
    turns[2] = dict(role="assistant", content="")
    if field == "tag":
        turns[2]["content"] = f"<tool_call>{json.dumps(call)}</tool_call>"
    else:
        turns[2][field] = [call] if field == "tool_calls" else call
    turns[3:5] = [dict(role="function", name="weather", content="上海阴")]
    out = _adapt(row, "tools")
    assert out["checks"]["observations"] == "unverified"
    assert json.loads(out["messages"][-3]["content"])["tool"] == "weather"


@pytest.mark.parametrize("issue", ["unknown", "schema", "duplicate_argument", "nonfinite", "wrong_id",
                                   "orphan", "write", "ref", "empty", "duplicate_id", "unknown_field"])
def test_no_guessing_or_schema_bypass(issue):
    row = _tool()
    turns = row["conversations"]
    tools = json.loads(turns[0]["tools"])
    calls = json.loads(turns[2]["tool_calls"])
    fn = calls[0]["function"]
    if issue == "unknown":
        fn["name"] = "unknown"
    elif issue == "schema":
        fn["arguments"] = {"city": 1}
    elif issue == "duplicate_argument":
        fn["arguments"] = '{"city":"a","city":"b"}'
    elif issue == "nonfinite":
        fn["arguments"] = '{"city":1e999}'
    elif issue == "wrong_id":
        turns[3]["tool_call_id"] = "other"
    elif issue == "orphan":
        del turns[4]
    elif issue == "write":
        tools[0]["function"]["name"] = "submit"
    elif issue == "ref":
        tools[0]["function"]["parameters"]["$ref"] = "https://invalid.test/schema"
    elif issue == "empty":
        turns[3]["content"] = ""
    elif issue == "duplicate_id":
        calls[0]["id"] = "b"
    else:
        turns[-1]["hidden"] = 42
    turns[0]["tools"], turns[2]["tool_calls"] = tools, calls
    with pytest.raises(Reject):
        _adapt(row, "tools")


def _write(path, rows):
    path.write_bytes(b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows))
    return path


def _read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _inputs(tmp_path):
    config = json.loads(Path("configs/data/review_candidates.json").read_bytes())
    config["dev_permyriad"] = 5000
    groups = {"train": [], "dev": []}
    for i in range(128):
        q = f"甲{i}？"
        _, split = _group([q], config)
        groups[split].append(q)
    a, b, c = groups["train"][:3]
    d = groups["dev"][0]
    plain = _reason()
    plain["conversations"][-1]["reasoning_content"] = ""
    source = _write(tmp_path / "raw.jsonl", [plain, *map(_reason, [a, b, c, d, a]), _reason(answer="8")])
    index = _write(tmp_path / "review.jsonl", [dict(source_line=i, reason="reasoning") for i in range(2, 8)])
    config.update(source_sha256=sha256_file(source), index_sha256=sha256_file(index))
    return source, index, config


def _approvals(folder):
    return [dict(source_line=row["source_line"], candidate_sha256=row["candidate_sha256"],
                 reviewer="synthetic", decision="keep")
            for row in _read(folder / "audit.jsonl") if row["reason"] == "needs_review"]


def test_cli_review_selection_holdout_guards_and_local_recipe_replay(tmp_path, monkeypatch):
    source, index, config = _inputs(tmp_path)
    folder, release, frozen = [tmp_path / name for name in ("scan", "approved", "frozen")]
    config_path = _write(tmp_path / "options.json", [config])
    monkeypatch.setattr("scripts.convert_candidates.RustBPETokenizer.from_directory",
                        lambda *args, **kwargs: TOK)
    main(["scan", str(source), str(index), "--config", str(config_path),
          "--tokenizer", "fixture", "--tokenizer-sha256", "a"*64, "--output", str(folder)])
    assert not (folder / "train.jsonl").exists()
    report = json.loads((folder / "manifest.json").read_bytes())
    assert report["decisions"]["reasoning"] == {"needs_review": 5, "wrong_integer_answer": 1}
    labels = _approvals(folder)
    assert [v["source_line"] for v in labels] == [2, 3, 4, 5, 6]
    del labels[2]
    approvals = _write(tmp_path / "labels.jsonl", labels)
    held_question = _read(source)[2]["conversations"][0]["content"]
    held = _write(tmp_path / "external.jsonl", [dict(prompt=held_question)])
    summary = export(folder, sha256_file(folder / "manifest.json"), approvals, sha256_file(approvals),
                     release, protect=[(held, sha256_file(held))])
    assert summary["counts"]["reasoning"] == dict(keep=2, duplicate_history=2, unreviewed=1)
    assert [r["source_line"] for r in _read(release / "train.jsonl")] == [2]
    assert [r["source_line"] for r in _read(release / "dev.jsonl")] == [5]
    freeze(release, sha256_file(release / "manifest.json"), TOK, frozen)
    recipe = json.loads((frozen / "recipe.json").read_bytes())
    train, dev = replay(recipe, TOK, config["max_seq_len"]+1)
    assert train[0]["source_line"] == 2 and dev[0]["source_line"] == 5
    with (release / "train.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA256"):
        replay(recipe, TOK, config["max_seq_len"]+1)


@pytest.mark.parametrize("bad", ["line", "hash", "invalid_json", "missing_label", "source_changed"])
def test_integrity_errors_leave_no_partial_publication(tmp_path, bad):
    source, index, config = _inputs(tmp_path)
    output = tmp_path / "scan"
    if bad == "line":
        index.write_bytes(index.read_bytes().replace(b'"source_line": 2', b'"source_line": 3'))
        config["index_sha256"] = sha256_file(index)
    elif bad == "hash":
        config["source_sha256"] = "0"*64
    elif bad == "invalid_json":
        source.write_bytes(b'{"a":1,"a":2}\n')
        config["source_sha256"] = sha256_file(source)
    elif bad == "missing_label":
        _write(index, _read(index)[:-1])
        config["index_sha256"] = sha256_file(index)
    else:
        source.write_bytes(source.read_bytes().replace(b'"5"', b'"6"'))
    with pytest.raises(ValueError):
        scan(source, index, config, TOK, output)
    assert not output.exists()


def test_stale_review_is_not_admitted_and_existing_outputs_are_preserved(tmp_path):
    source, index, config = _inputs(tmp_path)
    folder, release = tmp_path / "scan", tmp_path / "sft"
    scan(source, index, config, TOK, folder)
    with pytest.raises(FileExistsError):
        scan(source, index, config, TOK, folder)
    labels = _approvals(folder)
    labels[0]["candidate_sha256"] = "a"*64
    path = _write(tmp_path / "labels.jsonl", labels)
    with pytest.raises(ValueError, match="stale review"):
        export(folder, sha256_file(folder / "manifest.json"), path, sha256_file(path), release)
    assert not release.exists()


def test_near_question_and_shared_followup_protect_dev():
    db = sqlite3.connect(":memory:")
    try:
        index = QualityIndex(db, configuration({"near_method": "prefix", "near_threshold": .8}))
        question = "请按照上面表格的列名顺序，输出第一行的项目名称、价格、库存和备注"
        assert _index_questions(index, [question, "继续查"], ("dev", 0, 1)) == "keep"
        assert _index_questions(index, [question + "呀"], ("train", 0, 2)) == "near_cross_split"
        assert _index_questions(index, ["其他问题", "继续查"], ("train", 0, 3)) == "cross_split_question"
    finally:
        db.close()


def test_scan_retains_legacy_special_mapping_and_rejects_wrong_vocab(tmp_path):
    source, index, config = _inputs(tmp_path)
    legacy = Tokenizer()
    legacy.encode_special = lambda name: 12991 + list(SPECIAL_TOKEN_IDS_V1).index(name)
    report = scan(source, index, config, legacy, tmp_path / "legacy")
    assert report["special_tokens"]["<|bos|>"] == 12991
    config["vocab_size"] = 13000
    legacy.get_vocab_size = lambda: 32768
    with pytest.raises(ValueError, match="13000"):
        scan(source, index, config, legacy, tmp_path / "wrong")
