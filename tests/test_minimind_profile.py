import json

import pytest
import torch

from data.parquet.quality import raw_hash, sha256_file
from data.session_identity import compact_hash
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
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

    candidate = _tool()
    candidate["conversations"][1]["content"] = question("weather", False)
    candidate["conversations"][2]["reasoning_content"] = "Check both cities first."
    original = [dialogue(question("plain", True)), dialogue(question("other", False)),
                _reason(question("reason", False)), candidate]
    source = tmp_path / "sft_t2t.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in original), encoding="utf8")
    output = tmp_path / "data"
    summary = prepare(source, output, sha256_file(source), tokenizer=TOK, context=2048, dev_permyriad=5000)
    assert len(LCCC(output, "val")) == 1
    assert {row["task"] for row in LCCC(output, "train")} == {"single_turn", "reasoning", "reasoning_tools"}
    assert summary["coverage"]["train"]["reasoning_tools"]["supervised"] > 0
    assert supervision_labels({"task": "reasoning_tools", "path": "train.parquet"}) == (
        "reasoning_tools", "train.parquet")
    mixed = LCCC(output, "train")[2]["messages"]
    assert any(isinstance(row["content"], list) for row in mixed)
    assert any(row.get("metadata", {}).get("observation") for row in mixed)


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
    raw = _tool()
    raw["conversations"][0]["content"] = None
    raw["conversations"][2]["content"] = "First I will look up both cities."
    kind, row, error = _sft_record(raw, TOK, 2048, configuration({"reject": []}))
    assert kind == "reasoning_tools" and error is None
    trace, action = next(m["content"] for m in row["messages"] if isinstance(m["content"], list))
    assert trace["text"] == "First I will look up both cities."
    assert json.loads(action["text"])["tool"] == "batch"
