"""Effective precision and attention policy must agree before training collectives."""

from datetime import timedelta
import json

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.runtime_consistency import RuntimeSignatureError, validate_runtime_signature


def _signature(**changes):
    signature = {
        "compute_dtype": "torch.bfloat16",
        "strict_fp32": False,
        "tf32_enabled": True,
        "attention_backend": "sdpa",
        "fp8_recipe": None,
    }
    signature.update(changes)
    return signature


def _two_rank_worker(rank, store_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        signature = _signature()
        returned = validate_runtime_signature(signature, world_size=2, label="Base")
        assert returned == signature and returned is not signature
        json.dumps(returned, allow_nan=False)

        with pytest.raises(RuntimeSignatureError, match="qsa_model_sha256"):
            validate_runtime_signature(_signature(qsa_model_sha256=str(rank) * 64),
                                       world_size=2, label="Base")

        for field, changed_value in (
            ("compute_dtype", "torch.float32"),
            ("strict_fp32", True),
            ("tf32_enabled", False),
            ("attention_backend", "fa2"),
            ("fp8_recipe", "tensorwise"),
        ):
            signature = _signature(**{field: changed_value}) if rank else _signature()
            with pytest.raises(RuntimeSignatureError, match=field) as caught:
                validate_runtime_signature(signature, world_size=2, label="Base")
            assert "rank 0" in str(caught.value) and "rank 1" in str(caught.value)

        signature = _signature()
        if rank:
            del signature["fp8_recipe"]
        with pytest.raises(RuntimeSignatureError, match="rank 1: signature fields"):
            validate_runtime_signature(signature, world_size=2, label="SFT")

        # One rank's incorrect argument also waits for the other rank before
        # both reject it; no process exits before the all_gather_object.
        with pytest.raises(RuntimeSignatureError, match="rank 1: world_size=1"):
            validate_runtime_signature(_signature(), world_size=1 if rank else 2, label="RL")
    finally:
        dist.destroy_process_group()


def test_two_rank_mixed_policy_rejected_on_both_ranks(tmp_path):
    mp.spawn(_two_rank_worker, args=(str(tmp_path / "runtime-store"),), nprocs=2, join=True)


def test_single_rank_returns_checked_json_signature():
    signature = _signature(fp8_recipe="tensorwise")
    checked = validate_runtime_signature(signature, world_size=1, label="Base")
    assert checked == signature and checked is not signature
    json.dumps(checked, allow_nan=False)


@pytest.mark.parametrize("signature", [
    _signature(attention_backend="auto"),
    _signature(strict_fp32=1),
    _signature(qsa_model_sha256="bad"),
    _signature(fp8_recipe=object()),
    {"compute_dtype": "torch.float32"},
])
def test_single_rank_invalid_signature_rejected(signature):
    with pytest.raises(RuntimeSignatureError):
        validate_runtime_signature(signature, world_size=1, label="Base")
