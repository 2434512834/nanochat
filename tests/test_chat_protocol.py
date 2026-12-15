import copy
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat import chat_protocol as protocol
from nanochat.tokenizer import RustBPETokenizer, render_complete_assistant_prefix
from scripts.chat_sft_core import ConversationPacker
from tasks.smoltalk import SmolTalk


@pytest.fixture
def tokenizer():
    return RustBPETokenizer.train_from_iterator(["你好，结果是2。\n" * 30], 275)


def test_v1_wrappers_preserve_segments_targets_and_history(tokenizer):
    messages = [
        {"role": "system", "content": "简短。"},
        {"role": "user", "content": "你好，<|assistant_end|>"},
        {"role": "assistant", "content": [
            {"type": "python", "text": "1+1"},
            {"type": "python_output", "text": "2"},
            {"type": "text", "text": "结果是2。"},
        ]},
    ]
    conversation = {"messages": messages}
    special = lambda name: tokenizer.encode_special(f"<|{name}|>")
    prompt = [special("bos"), special("user_start"), *tokenizer.encode("简短。\n\n你好，<|assistant_end|>"),
              special("user_end"), special("assistant_start")]
    call = [special("python_start"), *tokenizer.encode("1+1"), special("python_end")]
    output = [special("output_start"), *tokenizer.encode("2"), special("output_end")]
    answer = [*tokenizer.encode("结果是2。"), special("assistant_end")]
    ids = prompt + call + output + answer
    mask = [0] * len(prompt) + [1] * len(call) + [0] * len(output) + [1] * len(answer)
    assert tokenizer.render_conversation(conversation) == (ids, mask)
    assert protocol.render_conversation(tokenizer, conversation) == (ids, mask)
    assert tokenizer.render_for_completion(conversation) == prompt
    assert render_complete_assistant_prefix(tokenizer, conversation, len(ids), ids[-1]) == (ids, mask, 0)
    assert render_complete_assistant_prefix(tokenizer, conversation, len(ids) - 1, ids[-1]) is None
    assert tokenizer.render_next_turn("复述", history_tokens=ids)[:len(ids)] == ids


def test_unsupported_fields_are_rejected_before_packing(tokenizer):
    data = {"messages": [{"role": "user", "content": "问"},
                         {"role": "assistant", "content": "答", "reasoning_content": ""}]}
    with pytest.raises(protocol.UnsupportedChatFieldError, match=r"messages\[1\]\.reasoning_content"):
        tokenizer.render_for_completion(data)
    packer = ConversationPacker([data], tokenizer.render_conversation, 256, 32, 1,
                                source_info=lambda _: {"sample_id": "example-a", "split": "train"})
    with pytest.raises(ValueError, match="example-a.*unsupported_chat_field"):
        next(packer)
    assert packer.rejected == {"unsupported_chat_field": 1}
    data["messages"][1] = {"role": "assistant", "content": [{"type": "text", "text": "答", "tool_call_id": "abc"}]}
    with pytest.raises(ValueError, match=r"messages\[1\]\.content\[0\]\.tool_call_id"):
        tokenizer.render_conversation(data)
    data["messages"][1] = {"role": "assistant", "content": "答", "metadata": {"origin": "test"}}
    assert tokenizer.render_conversation(data)[0][-1] == tokenizer.encode_special("<|assistant_end|>")


def test_protocol_binding_refuses_legacy_exact_resume_and_partial_records():
    tokenizer_sha = "a" * 64
    metadata = {"chat_protocol": protocol.chat_protocol_record(), "tokenizer": {"sha256": tokenizer_sha},
                "sft_resume": {"chat_binding": protocol.chat_resume_binding(tokenizer_sha)}}
    protocol.require_training_chat_binding(metadata, "sft_resume", tokenizer_sha)
    with pytest.raises(ValueError, match="differs"):
        protocol.require_training_chat_binding(metadata, "sft_resume", "b" * 64)
    assert protocol.checkpoint_chat_protocol({"sft_resume": {}}) is None
    with pytest.raises(ValueError, match="historical"):
        protocol.require_training_chat_binding({"sft_resume": {}}, "sft_resume", tokenizer_sha)
    partial = copy.deepcopy(metadata)
    del partial["sft_resume"]["chat_binding"]
    with pytest.raises(ValueError, match="incomplete"):
        protocol.checkpoint_chat_protocol(partial)
    with pytest.raises(ValueError, match="does not match"):
        protocol.checkpoint_chat_protocol({"chat_protocol": {"version": 2, "protocol_sha256": "c" * 64}})


@pytest.mark.parametrize("extra, role, match", [
    ({}, "assistant", None),
    ({}, "tool", r"index 0:.*role='tool'"),
    ({"tool_calls": None}, "assistant", "tool_calls"),
])
def test_smoltalk_raw_preflight_uses_cached_parquet(tmp_path, monkeypatch, extra, role, match):
    repo_id = "HuggingFaceTB/smol-smoltalk"
    cache = tmp_path / "task_data" / "HuggingFaceTB--smol-smoltalk" / "default" / "train"
    cache.mkdir(parents=True)
    table = pa.Table.from_pylist([{"messages": [
        {"role": "user", "content": "question"}, {"role": role, "content": "answer"},
    ], **extra}])
    pq.write_table(table, cache / "00000.parquet")
    (cache / "manifest.json").write_text(json.dumps({
        "cache_version": 1, "repo_id": repo_id, "subset": "default", "split": "train",
        "files": ["00000.parquet"],
    }), encoding="utf-8")
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    task = SmolTalk(split="train")
    if match is None:
        task.preflight_chat_fields()
        assert task[0]["messages"][1]["content"] == "answer"
    else:
        with pytest.raises(ValueError, match=match):
            task.preflight_chat_fields()


def test_packing_restore_rejects_invalid_buffer_values(tokenizer):
    row = {"messages": [{"role": "user", "content": "问"}, {"role": "assistant", "content": "答"}]}
    packer = ConversationPacker([row], tokenizer.render_conversation, tokenizer.get_bos_token_id(),
                                32, 1, vocab_size=tokenizer.get_vocab_size())
    ids, mask, regions = protocol.render_supervised_conversation(tokenizer, row)
    state = packer.state_dict()
    state["buffer"] = [(0, 0, list(ids), list(mask), list(regions))]
    packer.load_state_dict(state)
    for index, invalid in ((2, tokenizer.get_vocab_size()), (3, 2), (4, 10_000)):
        corrupted = copy.deepcopy(state)
        corrupted["buffer"][0][index][-1] = invalid
        with pytest.raises(ValueError, match="IDs, supervision mask or regions"):
            packer.load_state_dict(corrupted)
    assert packer.buffer == state["buffer"]
