"""Local-only FA3 validation for either supported offline switch."""

from contextlib import nullcontext
from functools import cache
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat import flash_attention


@pytest.mark.parametrize("offline_flag", ["NANOCHAT_OFFLINE", "HF_HUB_OFFLINE"])
def test_explicit_local_fa3_requires_cache_and_can_retry_after_repair(monkeypatch, offline_flag):
    for flag in ("NANOCHAT_OFFLINE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
                 "WANDB_MODE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_PROGRESS_BARS"):
        monkeypatch.setenv(flag, "0")
    monkeypatch.setenv(offline_flag, "1")
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(flash_attention, "_load_flash_attention_2", lambda: pytest.fail("unexpected FA2"))
    loader = cache(flash_attention._load_flash_attention_3.__wrapped__)
    monkeypatch.setattr(flash_attention, "_load_flash_attention_3", loader)
    interface = SimpleNamespace(flash_attn_func=lambda: None, flash_attn_with_kvcache=lambda: None)
    calls = []

    def get_kernel(name, *, revision):
        calls.append(name)
        if len(calls) == 1:
            raise FileNotFoundError("cache requires repair")
        return SimpleNamespace(flash_attn_interface=interface)

    client = SimpleNamespace(install_kernel=lambda name, *, revision: pytest.fail("unexpected install"),
                             has_kernel=lambda *args, **kwargs: pytest.fail("unexpected Hub access"),
                             get_kernel=get_kernel)
    monkeypatch.setitem(sys.modules, "kernels", client)
    report = {}
    resolve = flash_attention.resolve_attention_backend
    with pytest.raises(RuntimeError, match="fa3.*cache requires repair|fa3.*offline mode") as failure:
        resolve("cuda:0", torch.bfloat16, 64, "fa3", report=report)
    assert isinstance(failure.value.__cause__, FileNotFoundError)
    assert report["candidate"] == "fa3" and report["resolved_backend"] is None
    assert report["fallback_count"] == 0 and loader.cache_info().currsize == 0
    assert resolve("cuda:0", torch.bfloat16, 64, "auto", report=report).implementation is interface
    assert report["resolved_backend"] == "fa3" and len(calls) == 2
