import pytest

from scripts.probe_native_context import probe


def test_cpu_context_update():
    row = probe(24, "cpu")
    assert row["supervised_tokens"] == row["length"] == 24
    assert row["grad_norm"] > 0 and row["lm_head_delta"] > 0
    assert row["backend"] == "sdpa" and row["model_config_sha256"]


@pytest.mark.parametrize("length", [True, -1, 1, 131072])
def test_reject_unsafe_cpu_length(length):
    with pytest.raises(ValueError):
        probe(length, "cpu")
