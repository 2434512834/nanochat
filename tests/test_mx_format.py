"""Inference-only MXFP4 format regression; no quantization-aware training."""

import torch
import pytest

from nanochat.mx_quant import pack_fp4, unpack_fp4
from nanochat.model_config import GPTConfig, bind_model_config, parse_model_config
from nanochat.quantization import QuantizationConfig
from scripts.training_cli import base_parser


def test_fp4_scale_rounding_and_odd_width():
    row = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, -5., 6.] + [0.] * 24 + [24.])
    packed, scales = pack_fp4(row)
    assert scales.flatten().tolist() == [127, 129]
    assert packed[0, :4].tolist() == [0x20, 0x42, 0x64, 0x7e]
    expected = torch.tensor([0., 1., 1., 2., 2., 4., -4., 6.] + [0.] * 24 + [24.])
    torch.testing.assert_close(unpack_fp4(packed, scales, len(row), torch.float32), expected)


@pytest.mark.parametrize("old_flag", [False, True])
def test_removed_mx_qat_flag_is_rejected(old_flag):
    with pytest.raises(SystemExit):
        base_parser().parse_args(["--mx-qat"])
    document = bind_model_config(GPTConfig())
    document["model_config"]["mx_qat"] = old_flag
    with pytest.raises(ValueError, match="unknown GPTConfig fields.*mx_qat"):
        parse_model_config(document, require_digest=True)


def test_mxfp8_activation_is_inference_only():
    with pytest.raises(ValueError, match="inference-only"):
        QuantizationConfig(enabled=True, method="qat", qat_enabled=True,
                           weight_dtype="int8", activation_dtype="mx_fp8")
