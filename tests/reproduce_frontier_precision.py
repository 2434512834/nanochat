"""Original cross-precision diagnostics. Run explicitly with pytest on this file.

Both historical thresholds remain active. Failures here require attribution
alongside the independent precision oracles in test_frontier_precision_regressions.
"""
import math

import pytest
import torch

from test_frontier_precision_regressions import _inputs, _norms, _vjp, single_thread as single_thread

pytestmark = pytest.mark.usefixtures("single_thread")


def test_gdn_127_cpu_chunk_vs_fp32_serial():
    values, vec = _inputs(127)
    expected = _vjp(values, vec, serial=True, dtype=torch.float32)
    actual = _vjp(values, vec, serial=False, dtype=torch.float32)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)


def test_dsa_fp64_groups_vs_fp32_optimizer():
    grouped, optimizer = _norms()
    assert math.isclose(grouped, optimizer, rel_tol=1e-6), (grouped, optimizer)
