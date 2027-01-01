import json

import pytest
import torch

from data.parquet.quality import raw_hash, sha256_file
from data.session_identity import compact_hash
from nanochat.agent.evaluation import run_episode
from nanochat.agent.protocol import TOOL_ACTION_FORMAT, public_prompt, serialize
from nanochat.chat_protocol import render_complete_supervised_prefix, render_supervised_conversation
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.reasoning.protocol import REGION_IDS
from nanochat.training_routes.admission import prompt_key
from scripts.fetch_training_corpora import MINI, PINS, SIZES, inventory, validate
from scripts.chat_sft_core import supervision_labels
from scripts.prepare_minimind import _sft_record, prepare
from scripts.prepare_downloads import _jsonl
from nanochat.training_ops.quality_rules import configuration
from tasks.lccc import LCCC
from tests.test_review_candidates import TOK, _reason, _tool


def test_full_inventory_and_views(tmp_path):
    files = inventory("minimind-full")[MINI]
    jobs = [dict(repo=MINI, name=name, relative=dest, revision="a" * 40, size=SIZES[name], sha256=PINS[name])
            for name, dest in files.items()]
    validate(tmp_path, jobs, "minimind-full")
    with pytest.raises(ValueError, match="file size"):
        validate(tmp_path, [{**jobs[0], "size": 3_000_000_000}, *jobs[1:]], "minimind-full")
    src = tmp_path / "sft_t2t.jsonl"
    src.write_text(json.dumps(_reason()) + "\n", encoding="utf8")
    assert _jsonl(src, tmp_path) == {"reasoning": 1}


def test_base_conversion_rejects_text_that_would_fail_admission(tmp_path):
    texts = [
        next(text for n in range(100) if (
            int(raw_hash([42, compact_hash(text := f"document {n}")]), 16) % 10000 < 5000
        ) == val)
        for val in (True, False)
    ]
    source = tmp_path / "pretrain_t2t.jsonl"
    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in [*texts, "embedded\x00nul", "　"]),
                      encoding="utf8")
    result = prepare(source, tmp_path / "base", sha256_file(source), dev_permyriad=5000)
    assert result["rejected"]["text"] == {"empty_or_invalid_text": 2}
    assert all(result["coverage"][split]["text"]["rows"] == 1 for split in ("train", "val"))


def test_prepared_sft_trains_plain_reasoning_and_tool_episodes(tmp_path):
    def dialogue(text):
        return dict(conversations=[dict(role="user", content=text), dict(role="assistant", content="answer")])

    def question(prefix, val):
        return next(text for n in range(100) if (
            int(raw_hash([42, prompt_key(text := f"{prefix} {n}").hex()]), 16) % 10000 < 5000
        ) == val)

    candidate = _calculator()
    candidate["conversations"][1]["content"] = question("calculator", False)
    candidate["conversations"][2]["reasoning_content"] = "先核对公式。"
    original = [dialogue(question("plain", True)), dialogue(question("other", False)),
                _reason(question("reason", False)), candidate, dialogue("embedded\x00nul")]
    source = tmp_path / "sft_t2t.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in original), encoding="utf8")
    output = tmp_path / "data"
    summary = prepare(source, output, sha256_file(source), tokenizer=TOK, context=2048, dev_permyriad=5000)
    assert summary["rejected"]["single_turn"] == {"empty_or_invalid_text": 1}
    assert len(LCCC(output, "val")) == 1
    assert {row["task"] for row in LCCC(output, "train")} == {"single_turn", "reasoning", "reasoning_tools"}
    assert summary["coverage"]["train"]["reasoning_tools"]["supervised"] > 0
    assert supervision_labels({"task": "reasoning_tools", "path": "train.parquet"}) == (
        "reasoning_tools", "train.parquet")
    mixed = LCCC(output, "train")[2]["messages"]
    assert any(row.get("metadata", {}).get("tool_action_format") == TOOL_ACTION_FORMAT for row in mixed)
    assert any(row.get("metadata", {}).get("observation") for row in mixed)
    assert summary["prepared_region_target_counts"]["train"]["reasoning_tools"]["tool_argument"] > 0
    assert summary["tool_action_format"] == TOOL_ACTION_FORMAT


def test_tied_model_roundtrip_and_reserved_context():
    config = GPTConfig(sequence_len=4, vocab_size=64, n_head=2, n_kv_head=1, n_embd=32, n_layer=1,
                       text_profile="plain", compute_dtype="float32", tie_word_embeddings=True,
                       position={"base": 1_000_000, "max_position_embeddings": 8})
    model = GPT(config)
    model.init_weights()
    state = model.state_dict()
    assert "lm_head.weight" not in state
    with torch.device("meta"):
        loaded = GPT(parse_model_config(bind_model_config(config), require_digest=True))
    loaded.load_state_dict(state, assign=True)
    loaded.init_rotary_embeddings()
    assert loaded.lm_head.weight is loaded.transformer.wte.weight
    with pytest.raises(ValueError, match="RoPE reservation"):
        loaded.extend_training_context(9)
    loaded.extend_training_context(8)
    assert loaded.config.sequence_len == 8
    ids = torch.arange(8).unsqueeze(0)
    loaded(ids, ids).backward()
    assert loaded.transformer.wte.weight.grad is not None
    optimizer = loaded.setup_optimizer(matrix_optimizer="adamw")
    assert sum(p is loaded.lm_head.weight for g in optimizer.param_groups for p in g["params"]) == 1


def test_training_conversion_keeps_original_final_when_reasoning_is_long():
    quality = configuration({"reject": []})
    long = _reason("What follows?", "The original final answer.")
    reasoning = "First establish the constraints. Then compare the options. " * 50
    long["conversations"][-1]["reasoning_content"] = reasoning
    kind, row, error = _sft_record(long, TOK, 400, quality)
    assert kind == "reasoning" and error is None and row["cropped"] > 0 and row["inputs"] <= 400
    trace, answer = row["messages"][-1]["content"]
    assert reasoning.startswith(trace["text"]) and trace["text"].endswith(".")
    assert answer["text"] == "The original final answer."


def test_training_conversion_accepts_tool_menu_without_system_text_and_a_call_preamble():
    raw = _calculator("先计算。")
    kind, row, error = _sft_record(raw, TOK, 2048, configuration({"reject": []}))
    assert kind == "tools" and error is None
    action = json.loads(row["messages"][1]["content"])
    assert action == dict(preamble="先计算。", action=dict(tool="calculator", expression="6*7"))
    ids, mask, regions = render_supervised_conversation(TOK, row)
    assert regions.count(REGION_IDS["preamble"]) > 0
    assert regions.count(REGION_IDS["tool_argument"]) > 0
    assert sum(row["region_target_counts"].values()) == sum(mask)
    user_start, user_end = (TOK.encode_special(f"<|user_{suffix}|>") for suffix in ("start", "end"))
    observation_start = max(i for i, token in enumerate(ids) if token == user_start)
    observation_end = max(i for i, token in enumerate(ids) if token == user_end)
    assert not any(mask[observation_start:observation_end + 1])
    assert render_complete_supervised_prefix(TOK, row, len(ids) - 1, TOK.encode_special("<|assistant_end|>")) is None

    env = dict(protocol_version=2, action_format=TOOL_ACTION_FORMAT, interactive=True,
               tools=["calculator"], max_steps=3, max_tool_calls=2, goal={"answer": "42"})
    replies = [message["content"] for message in row["messages"] if message["role"] == "assistant"]
    prompt = public_prompt(env, raw["conversations"][1]["content"])
    assert prompt == row["messages"][0]["content"]
    trace = run_episode(prompt, env, lambda _messages, turn: replies[turn], expected_steps=2)
    assert trace["passed"] and trace["answer"] == "42"
    assert trace["trace"][0]["observation"] == row["messages"][2]["content"]
    assert trace["trace"][0]["event"]["effective_arguments"] == {"expression": "6*7"}


def test_strict_tool_admission_preserves_raw_class_on_rejection():
    quality = configuration({"reject": []})
    raw = _calculator()
    raw["conversations"][2]["reasoning_content"] = "核对原始数据。"
    assert _sft_record(raw, TOK, 10, quality) == ("reasoning_tools", None, "overlong")
    raw["conversations"][3]["content"] = '{"result":41}'
    assert _sft_record(raw, TOK, 2048, quality) == ("reasoning_tools", None, "unverified_calculator_result")
    raw["conversations"][3]["content"] = '{"error":"not verified"}'
    assert _sft_record(raw, TOK, 2048, quality) == ("reasoning_tools", None, "unknown_tool_error")
    assert _sft_record(_tool(), TOK, 2048, quality) == ("tools", None, "unsupported_runtime_tool")


def test_tool_menu_allows_no_call_but_requires_one_terminal_finish():
    quality = configuration({"reject": []})
    raw = _calculator()
    del raw["conversations"][2:4]
    kind, row, error = _sft_record(raw, TOK, 2048, quality)
    assert kind == "tools" and error is None
    assert row["messages"][-1]["content"] == serialize({"action": {"tool": "finish", "answer": "42"}})
    raw["conversations"].extend([dict(role="user", content="再做一次"), dict(role="assistant", content="42")])
    assert _sft_record(raw, TOK, 2048, quality) == ("tools", None, "finish_before_episode_end")


def test_verified_error_and_retry_have_exact_runtime_observations():
    from copy import deepcopy

    quality = configuration({"reject": []})
    raw = _calculator("先确认数字。")
    call_and_result = deepcopy(raw["conversations"][2:4])
    raw["conversations"][2]["reasoning_content"] = "这个算式可直接核验。"
    raw["conversations"][3]["content"] = '{"ok":false,"error":"TIMEOUT","error_type":"TIMEOUT"}'
    raw["conversations"][4:4] = call_and_result
    kind, row, error = _sft_record(raw, TOK, 2048, quality)
    assert kind == "reasoning_tools" and error is None
    steps = [{"tool": "calculator", "error": "TIMEOUT"}, {"tool": "calculator"}]
    env = dict(protocol_version=2, action_format=TOOL_ACTION_FORMAT, interactive=True,
               tools=["calculator"], faults={"calculator": ["TIMEOUT", None]},
               max_steps=4, max_tool_calls=3, max_retries=1,
               goal={"answer": "42", "constraints": {"steps": steps}})
    replies = [message["content"] for message in row["messages"] if message["role"] == "assistant"]
    first = json.loads(replies[0])
    assert set(first) == {"reasoning", "preamble", "action"}
    run = run_episode(row["messages"][0]["content"], env, lambda _messages, turn: replies[turn], expected_steps=3)
    assert run["passed"]
    assert [turn["observation"] for turn in run["trace"][:2]] == [
        message["content"] for message in row["messages"] if message.get("metadata", {}).get("observation")]
    assert all(turn["event"]["effective_arguments"] == {"expression": "6*7"} for turn in run["trace"][:2])
    raw["conversations"][6:6] = deepcopy(call_and_result)
    assert _sft_record(raw, TOK, 2048, quality) == ("reasoning_tools", None, "duplicate_or_excess_retry")


def _calculator(phrase=""):
    name = "calculate_math"
    parameters = {"type": "object", "properties": {"expression": {"type": "string"}},
                  "required": ["expression"], "additionalProperties": False}
    return dict(conversations=[
        dict(role="system", content=None, tools=[dict(function=dict(name=name, parameters=parameters))]),
        dict(role="user", content="请计算六乘七。"),
        dict(role="assistant", content=phrase, tool_calls=[dict(function=dict(name=name, arguments={"expression": "6*7"}))]),
        dict(role="tool", name=name, content='{"result":42}'),
        dict(role="assistant", content="42"),
    ])
