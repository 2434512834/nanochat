import hashlib
import json

import pytest

from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from scripts.chat_rl_state import stage_provenance, verify_stage_partition


def test_distill_dpo_rl_lineage(tmp_path):
    partition = {"version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05, "gsm8k": {"size": 3}}
    sha = "a" * 64
    chat = chat_resume_binding(sha)
    base = {"chat_protocol": chat_protocol_record(), "tokenizer": {"sha256": sha}}
    meta = dict(base, sft_resume={"config": {"validation_partition": partition},
                                  "chat_binding": chat, "format_version": 3, "data_fingerprint": "data"})

    def advance(source, objective, row):
        path = tmp_path / objective
        path.write_text(json.dumps(row))
        info = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        binding = {"objective": objective, "inputs": {"train": info}, "chat_binding": chat}
        binding["rl_provenance"] = stage_provenance(source, binding)
        return dict(base, stage_training=binding)

    def dev(text):
        return [{"messages": [{"role": "user", "content": text}]}]

    kd = advance(meta, "response_ce", dev("first question")[0])
    assert verify_stage_partition(kd, "distill", partition, dev("other")) == partition
    dpo = advance(kd, "dpo", {"prompt": "second"})
    assert verify_stage_partition(dpo, "dpo", partition, dev("other")) == partition
    for question in ("first  question", "second"):
        with pytest.raises(ValueError, match="overlap"):
            verify_stage_partition(dpo, "dpo", partition, dev(question))
    with pytest.raises(ValueError, match="provenance"):
        verify_stage_partition({"stage_training": {}}, "dpo", partition, [])
    (tmp_path / "response_ce").write_text(json.dumps(dev("different")[0]))
    with pytest.raises(ValueError, match="fingerprint"):
        verify_stage_partition(dpo, "dpo", partition, dev("other"))
