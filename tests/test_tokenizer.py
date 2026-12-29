"""
Test the tokenizer: BPE round-trips, special tokens, and conversation rendering.
Trains a tiny throwaway tokenizer in-process so the test is hermetic
(no dependency on ~/.cache/nanochat).

python -m pytest tests/test_tokenizer.py -v
"""

import hashlib
import json
import pickle

import pytest
import tiktoken
import torch

from nanochat.context_policy import ContextPolicy, render_completion_prompt
from nanochat import tokenizer as tokenizer_module
from nanochat.tokenizer import (
    RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN, get_token_bytes, render_complete_assistant_prefix,
)
from tasks.lccc import render_lccc_conversation

# a small corpus is enough to exercise the BPE machinery
CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "hello world, hello tokenizer, hello hello hello",
    "Numbers like 12345 and unicode like naïve café 你好 🙂 should survive.",
    "def f(x):\n    return x + 1\n",
] * 8

FIXED_SPECIAL_IDS = {
    "<|bos|>": 256,
    "<|user_start|>": 257,
    "<|user_end|>": 258,
    "<|assistant_start|>": 259,
    "<|assistant_end|>": 260,
    "<|python_start|>": 261,
    "<|python_end|>": 262,
    "<|output_start|>": 263,
    "<|output_end|>": 264,
}


@pytest.fixture(scope="module")
def tokenizer():
    vocab_size = 256 + len(SPECIAL_TOKENS) + 35 # bytes + specials + a few merges
    return RustBPETokenizer.train_from_iterator(iter(CORPUS), vocab_size)


@pytest.fixture(scope="module")
def legacy_tokenizer():
    mergeable_ranks = {bytes([byte]): byte for byte in range(256)}
    mergeable_ranks.update({b"aa": 256, b"aaaa": 257, b"aaaaaaaa": 258})
    special_tokens = {name: len(mergeable_ranks) + i for i, name in enumerate(SPECIAL_TOKENS)}
    return RustBPETokenizer(tiktoken.Encoding(
        name="rustbpe",
        pat_str=SPLIT_PATTERN,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    ), "<|bos|>")


def test_vocab_size(tokenizer):
    assert tokenizer.get_vocab_size() == 256 + len(SPECIAL_TOKENS) + 35


def test_encode_decode_roundtrip(tokenizer):
    for text in ["hello world", "naïve café 你好 🙂", "unseen tokens: zqxjkv"]:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


def test_decode_stream_buffers_incomplete_utf8(tokenizer):
    text = "你🙂\ufffd"
    data = text.encode("utf-8") + b"\xe4\xbd"
    # Force each byte into its own token regardless of the learned merges.
    token_ids = [tokenizer.enc.encode_single_token(bytes([byte])) for byte in data]

    chunks = list(tokenizer.decode_stream(iter(token_ids)))

    assert chunks == [*text, "\ufffd"]
    assert "".join(chunks) == tokenizer.decode(token_ids)


@pytest.mark.parametrize(
    ("corpus", "target_vocab_size", "actual_vocab_size"),
    [(CORPUS, 265, 265), (CORPUS, 280, 280), (["x"], 300, 265)],
    ids=["minimum", "learned-merges", "short-corpus"],
)
def test_special_tokens(corpus, target_vocab_size, actual_vocab_size, tmp_path):
    tokenizer = RustBPETokenizer.train_from_iterator(iter(corpus), target_vocab_size)
    tokenizer.save(tmp_path)
    saved = RustBPETokenizer.from_directory(tmp_path)
    snapshot = RustBPETokenizer.from_snapshot_bytes(tokenizer.to_snapshot_bytes())

    for encoding in (tokenizer, saved, snapshot):
        assert encoding.get_vocab_size() == actual_vocab_size
        assert encoding.get_bos_token_id() == 256
        assert {name: encoding.encode_special(name) for name in encoding.get_special_tokens()} == FIXED_SPECIAL_IDS
        for name, token_id in FIXED_SPECIAL_IDS.items():
            text_ids = encoding.encode(name)
            assert set(text_ids).isdisjoint(FIXED_SPECIAL_IDS.values())
            assert encoding.decode(text_ids) == name
            assert encoding.decode([token_id]) == name
        for token_id in range(actual_vocab_size):
            assert encoding.decode_single_token_bytes(token_id)


def test_fixed_special_ids_preserve_bpe_merge_order(legacy_tokenizer):
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["a" * 64]), 268)

    for text in ["aaaaa", "aaaaaaaaaaa", "a" * 160, "Aa?a!", "你好"]:
        legacy_ids = legacy_tokenizer.encode(text)
        expected_ids = [token_id if token_id < 256 else token_id + 9 for token_id in legacy_ids]
        assert tokenizer.encode(text) == expected_ids
        assert tokenizer.decode(expected_ids) == text


def test_encode_prepend_append(tokenizer):
    bos = tokenizer.get_bos_token_id()
    ids = tokenizer.encode("hello", prepend="<|bos|>", append="<|user_end|>")
    assert ids[0] == bos
    assert ids[-1] == tokenizer.encode_special("<|user_end|>")


def test_encode_batch(tokenizer):
    texts = ["hello", "world"]
    ids = tokenizer.encode(texts)
    assert isinstance(ids, list) and len(ids) == 2
    assert ids[0] == tokenizer.encode("hello")


@pytest.mark.parametrize("value", [True, False, -1, 10000, "not-a-special-token"])
@pytest.mark.parametrize("argument", ["prepend", "append"])
def test_encode_rejects_invalid_boundaries(tokenizer, argument, value):
    with pytest.raises(ValueError, match=argument):
        tokenizer.encode("hello", **{argument: value})


def test_batch_empty_inputs_and_thread_counts(tokenizer):
    texts = ["", "你🙂\r\n", "e\u0301\t  ", "ASCII 012", ""]
    expected = [tokenizer.encode(text) for text in texts]
    assert tokenizer.encode([]) == []
    assert tokenizer.encode([""], prepend=0) == [[0]]
    for threads in (1, 4, 8):
        assert tokenizer.encode(texts, num_threads=threads) == expected
    for wrong in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="num_threads"):
            tokenizer.encode([], num_threads=wrong)


@pytest.mark.parametrize("size,count,threads,parallel", [
    (192, 4, 4, False), (193, 4, 4, True), (4096, 1, 4, False),
    (193, 4, 1, False), (192, 129, 4, True),
])
def test_batch_dispatch_preserves_ids_and_boundaries(tokenizer, monkeypatch, size, count, threads, parallel):
    texts = [(str(i) + "甲e\u0301🙂" * size)[:size] for i in range(count)]
    kwargs = dict(prepend="<|bos|>", append="<|user_end|>")
    expected = [tokenizer.encode(text, **kwargs) for text in texts]
    calls = []
    original = tokenizer.enc.encode_ordinary_batch

    def batch(text, *, num_threads):
        calls.append(num_threads)
        return original(text, num_threads=num_threads)

    monkeypatch.setattr(tokenizer.enc, "encode_ordinary_batch", batch)
    assert tokenizer.encode(texts, num_threads=threads, **kwargs) == expected
    assert calls == ([threads] if parallel else [])
    with pytest.raises(ValueError, match="surrogate"):
        tokenizer.encode([*texts, chr(0xd800)], num_threads=threads)
    assert calls == ([threads] if parallel else [])


def test_regex_boundaries_survive_saving_for_inference(tmp_path):
    pieces = ["DIDN", "'T", " ", "１", "２", " cafe\u0301", "\r\n\n", "!?\r\n"]
    text = "".join(pieces)
    tokenizer = RustBPETokenizer.train_from_iterator(iter([text] * 8), 256 + len(SPECIAL_TOKENS) + 64)
    tokenizer.save(tmp_path)

    inference_tokenizer = RustBPETokenizer.from_directory(tmp_path)
    versions = tokenizer.get_encoding_versions()
    assert versions.keys() == {"rustbpe", "tiktoken"}
    assert inference_tokenizer.get_encoding_versions() == {}
    expected = [piece.encode("utf-8") for piece in pieces]
    snapshot_tokenizer = RustBPETokenizer.from_snapshot_bytes(tokenizer.to_snapshot_bytes(), versions=versions)
    assert snapshot_tokenizer.get_encoding_versions() == versions
    for encoding in (tokenizer, inference_tokenizer, snapshot_tokenizer):
        ids = encoding.encode(text)
        assert [encoding.decode_single_token_bytes(token_id) for token_id in ids] == expected
    assert inference_tokenizer.encode([text]) == [tokenizer.encode(text)]


def test_snapshot_rebuilds_tokenizer_with_canonical_order(tokenizer):
    source = tokenizer.enc
    reordered = RustBPETokenizer(tiktoken.Encoding(
        name=source.name,
        pat_str=source._pat_str,
        mergeable_ranks=dict(reversed(source._mergeable_ranks.items())),
        special_tokens=dict(reversed(source._special_tokens.items())),
    ), "<|bos|>")
    snapshot = tokenizer.to_snapshot_bytes()
    assert reordered.to_snapshot_bytes() == snapshot

    restored = RustBPETokenizer.from_snapshot_bytes(snapshot)
    assert restored.to_snapshot_bytes() == snapshot
    texts = ["naïve cafe\u0301 中文 👩\u200d💻\r\n", "<|bos|>", "<|assistant_end|>"]
    assert restored.encode(texts) == tokenizer.encode(texts)
    assert restored.get_bos_token_id() == tokenizer.get_bos_token_id()
    for token_id in range(tokenizer.get_vocab_size()):
        assert restored.decode_single_token_bytes(token_id) == tokenizer.decode_single_token_bytes(token_id)


def test_tokenizer_load_requires_valid_json_snapshot(legacy_tokenizer, tmp_path, monkeypatch):
    source = tmp_path / "legacy"
    source.mkdir()
    with (source / "tokenizer.pkl").open("wb") as handle:
        pickle.dump(legacy_tokenizer.enc, handle)
    old_metadata = b'{"old":true}\n'
    (source / "training_manifest.json").write_bytes(old_metadata)
    with monkeypatch.context() as guarded:
        guarded.setattr(pickle, "load", lambda *_: pytest.fail("ordinary loader read a pickle"))
        with pytest.raises(FileNotFoundError, match="tokenizer.json"):
            RustBPETokenizer.from_directory(source)
        (source / "tokenizer.json").write_bytes(b"not-json")
        with pytest.raises(ValueError, match="does not match its training manifest"):
            RustBPETokenizer.from_directory(source)
        standalone = tmp_path / "standalone"
        standalone.mkdir()
        (standalone / "tokenizer.json").write_bytes(b"not-json")
        with pytest.raises(ValueError, match="Invalid tokenizer snapshot JSON"):
            RustBPETokenizer.from_directory(standalone)


@pytest.mark.parametrize("field", ["format_version", "encoding_behavior_version"])
@pytest.mark.parametrize("version", [1, 99])
def test_snapshot_rejects_unsupported_version(tokenizer, field, version):
    snapshot = json.loads(tokenizer.to_snapshot_bytes())
    snapshot[field] = version
    with pytest.raises(ValueError, match="Unsupported tokenizer"):
        RustBPETokenizer.from_snapshot_bytes(json.dumps(snapshot).encode("utf-8"))


def test_snapshot_publish_is_immutable_and_interruption_leaves_no_partial_file(tokenizer, tmp_path, monkeypatch):
    from tokenizer_test_helpers import make_tokenizer

    tokenizer.save(tmp_path)
    original = tokenizer.to_snapshot_bytes()
    replacement = make_tokenizer()
    assert replacement.to_snapshot_bytes() != original

    new_directory = tmp_path / "new"

    def interrupted_publish(stage, destination):
        assert stage.read_bytes() == replacement.to_snapshot_bytes()
        assert not destination.exists()
        raise InterruptedError("stopped before publishing tokenizer")

    with monkeypatch.context() as stopped:
        stopped.setattr(tokenizer_module.os, "link", interrupted_publish)
        with pytest.raises(InterruptedError, match="stopped before publishing"):
            replacement.save(new_directory)

    assert RustBPETokenizer.from_directory(tmp_path).to_snapshot_bytes() == original
    assert not list(new_directory.iterdir())
    with pytest.raises(ValueError, match="overwrite"):
        replacement.save(tmp_path)
    replacement.save(new_directory)
    assert RustBPETokenizer.from_directory(new_directory).to_snapshot_bytes() == replacement.to_snapshot_bytes()


def test_snapshot_rejects_duplicate_ids(tokenizer):
    snapshot = json.loads(tokenizer.to_snapshot_bytes())
    snapshot["special_tokens"][0][1] = snapshot["mergeable_ranks"][0][1]
    corrupt = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError, match="unique, contiguous token IDs"):
        RustBPETokenizer.from_snapshot_bytes(corrupt)


def test_character_vocab_rank_cap_batch_and_snapshot():
    import base64

    texts = ["A复复制果🙂", "复\t制\r\n"]
    tok = RustBPETokenizer.train_from_iterator(iter(texts), 267, character=True)
    expanded = tok.with_instruction_tokens()
    restored = RustBPETokenizer.from_snapshot_bytes(expanded.to_snapshot_bytes())
    assert tok.encode("复制") == [265, 266]
    assert restored.encode("果🙂") == list("果🙂".encode())
    assert restored.encode("ABC") == [65, 66, 67]
    assert restored.encode("<|understand|>") == list(b"<|understand|>")
    assert restored.encode("复", prepend="<|understand|>", append="<|assistant_end|>") == [267, 265, 260]
    batch = ["A复制🙂\n" * 500, *texts, "", "e\u0301\u2028"]
    ids = restored.encode(batch, num_threads=2)
    assert ids == [restored.encode(text) for text in batch]
    assert [restored.decode(row) for row in ids] == batch
    for invalid in ("复制", b"\xFF\xFF"):
        forged = json.loads(expanded.to_snapshot_bytes())
        piece = invalid.encode("utf-8") if isinstance(invalid, str) else invalid
        forged["mergeable_ranks"][-1][0] = base64.b64encode(piece).decode("ascii")
        encoded = json.dumps(forged, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        with pytest.raises(ValueError, match="character token"):
            RustBPETokenizer.from_snapshot_bytes(encoded)


def test_snapshot_checks_duplicate_json_keys_and_vocab_size_before_decoding(tokenizer, monkeypatch):
    payload = tokenizer.to_snapshot_bytes()
    monkeypatch.setattr(tokenizer_module.base64, "b64decode", lambda *_args, **_kwargs: pytest.fail("decoded too early"))
    for prefix in (b'{"format_version":1,', b'{"extra":{"key":1,"key":2},'):
        with pytest.raises(ValueError, match="Duplicate JSON key"):
            RustBPETokenizer.from_snapshot_bytes(prefix + payload[1:])
    with pytest.raises(ValueError, match="does not match expected size"):
        RustBPETokenizer.from_snapshot_bytes(payload, expected_vocab_size=258)


def test_snapshot_limits_are_shared_between_memory_and_disk(tokenizer, tmp_path, monkeypatch):
    tokenizer.save(tmp_path)
    monkeypatch.setattr(tokenizer_module, "MAX_TOKENIZER_SNAPSHOT_BYTES", 10)
    with pytest.raises(ValueError, match="exceeds 10 bytes"):
        RustBPETokenizer.from_snapshot_bytes(tokenizer.to_snapshot_bytes())
    with pytest.raises(ValueError, match="exceeds 10 bytes"):
        RustBPETokenizer.from_directory(tmp_path)


def test_unapproved_pattern_rejected_even_with_bound_sha(tokenizer, tmp_path):
    encoding = tokenizer.enc
    historical = RustBPETokenizer(tiktoken.Encoding(
        name=encoding.name, pat_str=r"(?s:.+)", mergeable_ranks=encoding._mergeable_ranks,
        special_tokens=encoding._special_tokens,
    ), "<|bos|>")
    historical.save(tmp_path)
    data = historical.to_snapshot_bytes()
    digest = hashlib.sha256(data).hexdigest()
    (tmp_path / "training_manifest.json").write_text(json.dumps({
        "schema_version": 2, "tokenizer_snapshot_sha256": digest,
        "actual_vocab_size": historical.get_vocab_size(), "encoding_versions": {},
        "outputs": {"tokenizer.json": {"sha256": digest, "size": len(data)}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Unapproved tokenizer split pattern"):
        RustBPETokenizer.from_directory(tmp_path)
    with pytest.raises(ValueError, match="expected fingerprint"):
        RustBPETokenizer.from_directory(tmp_path, expected_sha256="f" * 64)
    with pytest.raises(ValueError, match="Unapproved tokenizer split pattern"):
        RustBPETokenizer.from_directory(tmp_path, expected_sha256=digest)


def test_token_byte_lengths_come_from_the_active_encoding(tokenizer, monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    lengths = get_token_bytes(tokenizer=tokenizer)
    byte_token_id = tokenizer.enc._mergeable_ranks[b"\xff"]
    assert lengths[byte_token_id] == 1
    assert lengths[list(FIXED_SPECIAL_IDS.values())].tolist() == [0] * len(FIXED_SPECIAL_IDS)
    for text in ["你好", "cafe\u0301", "👩\u200d💻"]:
        assert sum(lengths[tokenizer.encode(text)]).item() == len(text.encode("utf-8"))
    tokenizer.save(tmp_path / "tokenizer")
    corrupted = lengths.clone()
    corrupted[byte_token_id] = 2
    torch.save(corrupted, tmp_path / "tokenizer" / "token_bytes.pt")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("BPB read the derived cache"))
    assert torch.equal(get_token_bytes(), lengths)


def test_render_conversation_masks(tokenizer):
    conversation = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello!"},
        {"role": "user", "content": "bye"},
        {"role": "assistant", "content": "later"},
    ]}
    ids, mask = tokenizer.render_conversation(conversation)
    assert len(ids) == len(mask)
    # first token is bos and is not supervised
    assert ids[0] == tokenizer.get_bos_token_id() and mask[0] == 0
    # supervised tokens are exactly: assistant content + assistant_end tokens
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    supervised_ids = [i for i, m in zip(ids, mask) if m == 1]
    expected = tokenizer.encode("hello!") + [assistant_end] + tokenizer.encode("later") + [assistant_end]
    assert supervised_ids == expected
    # user content tokens are never supervised
    user_start = tokenizer.encode_special("<|user_start|>")
    assert all(m == 0 for i, m in zip(ids, mask) if i == user_start)


def test_v2_render_conversation_is_rejected(tokenizer, monkeypatch):
    monkeypatch.setattr(tokenizer, "chat_protocol_version", 2, raising=False)
    with_system = {"messages": [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
    ]}
    with pytest.raises(ValueError, match="Unsupported chat protocol"):
        tokenizer.render_conversation(with_system)


def test_leading_system_messages_are_preserved_in_order(tokenizer):
    messages = [{"role": "system", "content": "甲"}, {"role": "system", "content": "乙"},
                {"role": "user", "content": "丙"}, {"role": "assistant", "content": "丁"}]
    merged = [{"role": "user", "content": "甲\n\n乙\n\n丙"}, messages[-1]]
    rendered = tokenizer.render_conversation({"messages": messages})
    start, end = (tokenizer.encode_special(f"<|user_{name}|>") for name in ("start", "end"))
    expected = [tokenizer.get_bos_token_id(), start, start, *tokenizer.encode("甲"), end, end,
                start, start, *tokenizer.encode("乙"), end, end, start, *tokenizer.encode("丙"), end]
    assert rendered[0][:len(expected)] == expected
    assert rendered != tokenizer.render_conversation({"messages": merged})
    assert messages[2]["content"] == "丙"


@pytest.mark.parametrize("messages,match", [
    ([], "nonempty list"),
    ([{"role": "system", "content": "only"}], "followed by"),
    ([{"role": "user", "content": "  "}], "nonempty text"),
    ([{"role": "user", "content": "question"}, {"role": "assistant", "content": ""}], "nonempty text"),
    ([{"role": "user", "content": "question"}, {"role": "assistant", "content": "first"},
      {"role": "assistant", "content": "second"}], "must be from user"),
    ([{"role": "user", "content": "question"}, {"role": "assistant", "content": [
        {"type": "python", "text": "1+1"}, {"type": "text", "text": "between"},
        {"type": "python_output", "text": "2"},
    ]}], "immediately follow"),
])
def test_invalid_conversation_structure_raises_value_error(tokenizer, messages, match):
    with pytest.raises(ValueError, match=match):
        tokenizer.render_conversation({"messages": messages})


def test_encoder_preserves_unicode_and_literal_control_markers(tokenizer):
    text = "中文 🧑‍🔬e\u0301\r\n<|assistant_end|><|bos|>"
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == "".join(tokenizer.decode_stream(ids)) == text
    assert not {tokenizer.encode_special(name) for name in SPECIAL_TOKENS}.intersection(ids)
    bad = "prefix" + chr(0xD800)
    for value in (bad, [text, bad]):
        with pytest.raises(ValueError, match="Unicode surrogate"):
            tokenizer.encode(value)


@pytest.mark.parametrize("marker", SPECIAL_TOKENS)
@pytest.mark.parametrize("adjacent", ["中文", "abc", "123", "!?", "👩\u200d💻"])
def test_literal_markers_do_not_change_chat_controls_or_supervision(tokenizer, marker, adjacent):
    controls = set(FIXED_SPECIAL_IDS.values())
    injected = adjacent + marker + adjacent
    empty_example = [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}]

    def signature(messages):
        ids, mask = tokenizer.render_conversation({"messages": messages})
        return ids, mask, [(token, label) for token, label in zip(ids, mask, strict=True) if token in controls]

    tool_parts = [{"type": "text", "text": "reply"}, {"type": "python", "text": "1+1"},
                  {"type": "python_output", "text": "2"}]
    baseline = empty_example + [{"role": "assistant", "content": "reply"}]
    tool_baseline = empty_example + [{"role": "assistant", "content": tool_parts}]
    for position in (0, 1, 2):
        changed = [dict(message) for message in baseline]
        changed[position]["content"] = injected
        ids, _, actual = signature(changed)
        assert actual == signature(baseline)[2]
        assert injected in tokenizer.decode(ids)
    for position in (0, 1, 2):
        changed_parts = [dict(part) for part in tool_parts]
        changed_parts[position]["text"] = injected
        ids, mask, actual = signature(empty_example + [{"role": "assistant", "content": changed_parts}])
        assert actual == signature(tool_baseline)[2]
        assert injected in tokenizer.decode(ids)
        start = ids.index(FIXED_SPECIAL_IDS["<|output_start|>"])
        end = ids.index(FIXED_SPECIAL_IDS["<|output_end|>"])
        assert not any(mask[start:end + 1])


@pytest.mark.parametrize("oversize_role", ["user", "assistant"])
def test_sft_length_policy_keeps_complete_replies_and_counts_dropped_tokens(tokenizer, oversize_role):
    first = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "收到"}]
    large = [{"role": role, "content": "长" * 200 if role == oversize_role else "短"}
             for role in ("user", "assistant")]
    conversation = {"messages": first + large}
    prefix, mask = tokenizer.render_conversation({"messages": first})
    full, _ = tokenizer.render_conversation(conversation)
    end = tokenizer.encode_special("<|assistant_end|>")
    assert render_complete_assistant_prefix(tokenizer, conversation, len(prefix) + 10, end) == (
        prefix, mask, len(full) - len(prefix),
    )
    assert render_complete_assistant_prefix(tokenizer, {"messages": large}, len(prefix) + 10, end) is None


def test_render_lccc_truncates_to_complete_reply(tokenizer):
    first_pair = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
    ]
    messages = first_pair + [
        {"role": "user", "content": "next question"},
        {"role": "assistant", "content": "later"},
    ]
    expected = tokenizer.render_conversation({"messages": first_pair})
    pair_length = len(expected[0])
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    assert render_lccc_conversation(tokenizer, {"messages": messages}, pair_length + 2, assistant_end) == expected
    assert render_lccc_conversation(tokenizer, {"messages": messages}, pair_length - 1, assistant_end) is None


def test_render_conversation_tool_parts(tokenizer):
    # python tool calls are supervised, python outputs (come from the interpreter) are not
    conversation = {"messages": [
        {"role": "user", "content": "add"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "sure"},
            {"type": "python", "text": "1+1"},
            {"type": "python_output", "text": "2"},
            {"type": "text", "text": "it is 2"},
        ]},
    ]}
    ids, mask = tokenizer.render_conversation(conversation)
    python_start = tokenizer.encode_special("<|python_start|>")
    output_start = tokenizer.encode_special("<|output_start|>")
    output_end = tokenizer.encode_special("<|output_end|>")
    # the tool call and its delimiters are supervised
    assert mask[ids.index(python_start)] == 1
    # the interpreter output and its delimiters are not
    start, end = ids.index(output_start), ids.index(output_end)
    assert all(m == 0 for m in mask[start:end + 1])


def test_render_conversation_truncation(tokenizer):
    conversation = {"messages": [
        {"role": "user", "content": "hello " * 100},
        {"role": "assistant", "content": "world " * 100},
    ]}
    ids, mask = tokenizer.render_conversation(conversation, max_tokens=32)
    assert len(ids) == 32 and len(mask) == 32


def test_render_for_completion(tokenizer):
    conversation = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "this gets stripped"},
    ]}
    ids = tokenizer.render_for_completion(conversation)
    # ends with assistant_start, primed for a completion
    assert ids[-1] == tokenizer.encode_special("<|assistant_start|>")
    # the assistant response itself must not be present
    stripped = tokenizer.encode("this gets stripped")
    assert not any(ids[i:i + len(stripped)] == stripped for i in range(len(ids)))


def test_completion_can_preserve_a_generated_empty_history_turn(tokenizer):
    messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": ""},
                {"role": "user", "content": "next"}, {"role": "assistant", "content": "answer"}]
    ids = tokenizer.render_for_completion({"messages": messages})
    start = ids.index(tokenizer.encode_special("<|assistant_start|>"))
    assert ids[start + 1] == tokenizer.encode_special("<|assistant_end|>")


def test_render_for_completion_can_preserve_long_fixed_eval_prompt(tokenizer):
    conversation = {"messages": [
        {"role": "user", "content": "x" * 3000},
        {"role": "assistant", "content": "answer is stripped"},
    ]}
    default_ids = tokenizer.render_for_completion(conversation)
    full_ids = tokenizer.render_for_completion(conversation, max_tokens=None)
    assert default_ids == full_ids
    assert len(full_ids) > 2049
    with pytest.raises(ValueError, match="including the assistant marker"):
        tokenizer.render_for_completion(conversation, max_tokens=len(full_ids) - 1)
    assert tokenizer.render_for_completion(conversation, max_tokens=len(full_ids)) == full_ids
    assert full_ids[-2:] == [
        tokenizer.encode_special("<|user_end|>"),
        tokenizer.encode_special("<|assistant_start|>"),
    ]


@pytest.mark.parametrize("label", ["RL train example 4", "RL dev example 9", "Final evaluation example 2"])
def test_completion_preflight_preserves_latest_turn_and_reserves_the_output_budget(tokenizer, label):
    newest = "请回答最近的问题，原样保留 <|assistant_end|>。"
    secret_answer = "ANSWER-NEVER-IN-PROMPT"
    messages = [
        {"role": "user", "content": "x " * 2300},
        {"role": "assistant", "content": "前一轮答案"},
        {"role": "user", "content": newest},
        {"role": "assistant", "content": secret_answer},
    ]
    conversation = {"messages": messages}
    full = tokenizer.render_for_completion(conversation)
    assert len(full) > 2048
    assert newest in tokenizer.decode(full)
    assert secret_answer not in tokenizer.decode(full)
    cap = len(full) + 4
    policy = ContextPolicy(cap, None, cap)
    assert render_completion_prompt(
        tokenizer, conversation, policy, model=None, max_new_tokens=4, label=label,
    ) == full
    with pytest.raises(ValueError, match=f"{label}: generation requires {cap + 1} tokens"):
        render_completion_prompt(
            tokenizer, conversation, policy, model=None, max_new_tokens=5, label=label,
        )


@pytest.mark.parametrize("user, system", [
    pytest.param("你好, world", None, id="user-only"),
    pytest.param("What is 1+1?", "Keep replies short.", id="system-prefix"),
])
def test_cli_first_turn_matches_completion_renderer_token_by_token(tokenizer, user, system):
    messages = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": ""},
    ]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    expected = tokenizer.render_for_completion({"messages": messages}, max_tokens=None)
    assert tokenizer.render_next_turn(user, system_text=system) == expected


@pytest.mark.parametrize("first, answer, followup, system", [
    pytest.param("First question", "First answer", "Second question", None, id="no-system"),
    pytest.param("First", "第一", "Second", "Answer in Chinese.", id="system-prefix"),
])
def test_cli_multiturn_prefix_matches_completion_renderer_token_by_token(
    tokenizer, first, answer, followup, system,
):
    previous = [
        {"role": "user", "content": first},
        {"role": "assistant", "content": answer},
    ]
    if system:
        previous.insert(0, {"role": "system", "content": system})
    history, _ = tokenizer.render_conversation({"messages": previous}, max_tokens=None)
    expected = tokenizer.render_for_completion({"messages": [
        *previous,
        {"role": "user", "content": followup},
        {"role": "assistant", "content": ""},
    ]}, max_tokens=None)
    actual = tokenizer.render_next_turn(followup, history_tokens=history, system_text=system)
    assert actual[:len(history)] == history
    assert actual == expected


def test_cli_tool_prefix_matches_completion_renderer_token_by_token(tokenizer):
    previous = [
        {"role": "user", "content": "Calculate"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "I'll check: "},
            {"type": "python", "text": "print(1+1)"},
            {"type": "python_output", "text": "2"},
            {"type": "text", "text": "The result is 2."},
        ]},
    ]
    history, _ = tokenizer.render_conversation({"messages": previous}, max_tokens=None)
    expected = tokenizer.render_for_completion({"messages": [
        *previous,
        {"role": "user", "content": "Use that result"},
        {"role": "assistant", "content": ""},
    ]}, max_tokens=None)
    actual = tokenizer.render_next_turn("Use that result", history_tokens=history)
    assert actual[:len(history)] == history
    assert actual == expected
    assert tokenizer.encode_special("<|python_start|>") in actual
    assert tokenizer.encode_special("<|output_start|>") in actual


def test_cli_next_turn_preserves_generated_special_tokens(tokenizer):
    history = tokenizer.render_next_turn("Run code") + [
        tokenizer.encode_special("<|python_start|>"),
        *tokenizer.encode("print(1+1)"),
        tokenizer.encode_special("<|python_end|>"),
        tokenizer.encode_special("<|output_start|>"),
        *tokenizer.encode("2"),
        tokenizer.encode_special("<|output_end|>"),
        tokenizer.encode_special("<|assistant_end|>"),
    ]
    actual = tokenizer.render_next_turn("And now?", history_tokens=history)
    assert actual[:len(history)] == history
    assert actual[len(history):] == tokenizer.render_next_turn("And now?")[1:]
