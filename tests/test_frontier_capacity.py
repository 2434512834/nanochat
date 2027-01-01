import json
from pathlib import Path

import pytest

from scripts import frontier_capacity as capacity


def test_d32_matches_existing_contract(capsys):
    spec = json.loads(Path("configs/training/d32_preflight.json").read_bytes())
    capacity.main(["--json", "--scale", "D32", "--variant", "dsa"])
    report = json.loads(capsys.readouterr().out)
    row, = report["rows"]
    assert row["total_params"] == spec["parameters"] and row["width"] == spec["width"]
    assert row["ffn_width"] == spec["ffn"]
    assert row["total_params"] == row["active_params_per_token"]
    assert row["estimated_seconds"] is None and not report["training_executed"]
    assert report["accumulation_steps"] == 128
    sizes = row["estimated_bytes"]
    assert sizes["allreduce_sent_per_rank_per_step"] == 0
    assert sizes["attention_unblocked_dsa_kv_proxy"] > 0
    assert sizes["checkpoint_payload"] == sizes["weights"] + sizes["optimizer_state"]


def test_expert_top_k_and_padded_vocab(capsys):
    capacity.main(["--json", "--scale", "100M", "--variant", "gqa", "--variant", "moe",
                   "--vocab-size", "32769", "--context", "12288", "--batch-tokens", "245760",
                   "--tokens", "737280", "--assumed-tflops", "100"])
    report = json.loads(capsys.readouterr().out)
    dense, moe = report["rows"]
    assert report["steps"] == 3 and report["accumulation_steps"] == 20
    assert dense["embedding_params"] >= 32769*dense["width"] and dense["kv_heads"] == 4
    assert dense["total_params"] == dense["non_embedding_params"] + dense["embedding_params"]
    assert moe["active_routed_params"] * 4 == moe["routed_params"] > 0
    assert moe["active_params_per_token"] == moe["total_params"] - 3 * moe["active_routed_params"]
    assert moe["active_matmul_params"] < moe["active_params_per_token"] < moe["total_params"]
    assert moe["estimated_training_flops"] == moe["estimated_flops_per_token"] * 737280
    assert moe["estimated_seconds"] == pytest.approx(moe["estimated_training_flops"]/1e14)


@pytest.mark.parametrize("args", [
    ["--context", "12288"], ["--microbatch", "0"], ["--tokens", "32"], ["--replicas", "0"],
    ["--vocab-size", "-1"], ["--assumed-tflops", "nan"], ["--assumed-tflops", "0"],
])
def test_invalid_inputs_fail_before_model(args, capsys):
    with pytest.raises(SystemExit) as exc:
        capacity.main(["--json", *args])
    assert exc.value.code == 2 and not capsys.readouterr().out
