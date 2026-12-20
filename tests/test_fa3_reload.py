"""Run in the native CUDA environment, independently of Qwen's HF environment."""
import os
import pytest

pytestmark = pytest.mark.skipif(os.getenv("NANOCHAT_TEST_FA3_RELOAD") != "1",
                                reason="requires cached FA3 kernel and a supported GPU")


@pytest.mark.parametrize("clear", [False, True], ids=["device-alias", "clear-cache"])
def test_repeated_kernel_import(clear):
    import torch
    from nanochat.flash_attention import _load_flash_attention_3 as load

    device = f"cuda:{torch.cuda.current_device()}"
    first = load(device)
    assert callable(first.flash_attn_func)
    if clear:
        load.cache_clear()
    second = load(device if clear else "cuda")
    assert callable(second.flash_attn_func)
