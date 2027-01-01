"""Test doubles for training boundaries. Each run owns its own poll sequence."""

import pytest
import torch


def stop_sequence(*requested: bool):
    """Replace StopSignals with an exact sequence. Unexpected extra polls fail the test."""
    polls = iter(requested)

    class ScriptedStop:
        @property
        def requested(self):
            return next(polls)

        def install(self):
            pass

        def restore(self):
            pass

    return ScriptedStop


@pytest.fixture(autouse=True)
def strict_fp32():
    """Isolate FP32 references from TF32 settings inherited through checkpoint loads."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)
