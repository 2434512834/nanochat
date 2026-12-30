"""Source and tokenizer identity must survive long-document token-cache hits."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.tokenizer import RustBPETokenizer
from scripts import accept_real_long_context as long_run


def test_real_document_token_cache_binds_source_and_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setattr(long_run, "LENGTHS", (8,))
    text = "The same continuous document contains enough words to cross the test boundary."
    parquet = tmp_path / "source.parquet"
    snapshot = tmp_path / "tokenizer.json"
    work = tmp_path / "cache"
    pq.write_table(pa.table({"text": [text]}), parquet)
    tokenizer = RustBPETokenizer.train_from_iterator([text], 320)
    snapshot.write_bytes(tokenizer.to_snapshot_bytes())

    first, loaded = long_run.prepare_tokens(parquet, work, snapshot)
    second, _ = long_run.prepare_tokens(parquet, work, snapshot)
    assert torch.equal(first, second)
    assert first.tolist() == loaded.encode(text)
    assert json.loads((work / "token_cache.json").read_text())["tokenizer_sha256"]

    pq.write_table(pa.table({"text": [text + " A changed source."]}), parquet)
    with pytest.raises(ValueError, match="Source document or tokenizer changed"):
        long_run.prepare_tokens(parquet, work, snapshot)
