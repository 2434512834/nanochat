import json

import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.tokenizer import ISN_TOKENS, RustBPETokenizer
from scripts.migrate_instruction_vocab import migrate
from tests.tokenizer_test_helpers import make_tokenizer


def test_append_only_special_tokens():
    old = make_tokenizer()
    new = old.with_instruction_tokens()
    for tok in (old, new):
        loaded = RustBPETokenizer.from_snapshot_bytes(tok.to_snapshot_bytes())
        assert loaded.to_snapshot_bytes() == tok.to_snapshot_bytes()
        assert loaded.encode("aabb复制🙂") == old.encode("aabb复制🙂")
    for i, name in enumerate(ISN_TOKENS, old.get_vocab_size()):
        assert new.encode_special(name) == i and new.decode([i]) == name
        assert i not in new.encode(name)
    snapshot = json.loads(new.to_snapshot_bytes())
    snapshot["format_version"] = 2
    snapshot["special_token_registry_version"] = 2
    legacy = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    loaded = RustBPETokenizer.from_snapshot_bytes(legacy)
    assert loaded.to_snapshot_bytes() == legacy
    assert loaded.get_special_tokens() == new.get_special_tokens()
    snapshot["special_token_registry_version"] = 1
    with pytest.raises(ValueError, match="legacy layout"):
        RustBPETokenizer.from_snapshot_bytes(json.dumps(snapshot).encode())


@pytest.mark.parametrize("cross_padding_boundary", [False, True])
def test_model_only_branch(tmp_path, cross_padding_boundary):
    tok = make_tokenizer()
    if cross_padding_boundary:
        import tiktoken
        ranks = tok.enc._mergeable_ranks.copy()
        for n in range(3, 55):
            ranks[b"a"*n] = len(ranks) + len(tok.get_special_tokens())
        tok = RustBPETokenizer(tiktoken.Encoding(tok.enc.name, pat_str=tok.enc._pat_str,
                               mergeable_ranks=ranks, special_tokens=tok.enc._special_tokens), "<|bos|>")
        assert tok.get_vocab_size() == 319
    cfg = GPTConfig(sequence_len=64, vocab_size=tok.get_vocab_size(), n_layer=2,
                    n_head=2, n_kv_head=1, n_embd=64, mtp_attention=True)
    model = GPT(cfg)
    model.init_weights()
    state = model.state_dict()
    src, dst = tmp_path / "old", tmp_path / "new"
    save_checkpoint(src, 12, state, None, dict(bind_model_config(cfg), step=12), tokenizer=tok)
    migrate(src, 12, dst)
    expanded, optim, meta, new = load_checkpoint_with_tokenizer(dst, 0, torch.device("cpu"))
    assert optim is None and meta["optimizer_ranks"] == []
    assert new.get_vocab_size() == tok.get_vocab_size() + 2
    for name, old in state.items():
        actual = expanded[name]
        if name in {"lm_head.weight", "transformer.wte.weight"}:
            n = tok.get_vocab_size()
            assert not torch.equal(old[n:n+2], actual[n:n+2])
            actual, old = actual[:n], old[:n]
        torch.testing.assert_close(actual, old, rtol=0, atol=0)
    with pytest.raises(ValueError, match="new checkpoint"):
        migrate(src, 12, dst)


def test_new_training_manifest_records_appended_tokens(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.tok_train import canonical_sha256, main
    data, dest = tmp_path / "data", tmp_path / "tokenizer"
    for split in ("train","val"):
        (data / split).mkdir(parents=True)
        pq.write_table(pa.table({"text":["把ABC复制给我"*8]}), data / split / "part.parquet")
    args = ["--dataset-path", str(data), "--output-dir", str(dest), "--vocab-size", "288",
            "--max-chars", "45", "--doc-cap", "45", "--instruction-tokens"]
    assert main(args) == main(args) == 0
    manifest_path = dest / "training_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert "special_token_registry_version" not in manifest["sampling_policy"]
    assert manifest["sampling_policy"]["appended_special_tokens"] == list(ISN_TOKENS)
    assert set(ISN_TOKENS) <= RustBPETokenizer.from_directory(dest).get_special_tokens()
    policy = manifest["sampling_policy"]
    del policy["appended_special_tokens"]
    policy["special_token_registry_version"] = 2
    manifest["identity_sha256"] = canonical_sha256(policy)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert main(args) == 0
