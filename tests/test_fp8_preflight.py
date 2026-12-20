import json

import pytest
import torch

from scripts.fp8_preflight import inventory, main, run_case
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser


def test_speedrun_shapes_and_chunk_boundary():
    args = base_parser().parse_args(["--depth=24", "--device-batch-size=16", "--fp8"])
    model = preview_model(args, 32768, "bfloat16")
    shapes = inventory(model, args.device_batch_size)
    assert "lm_head" in shapes[32768, 1536, 32768]
    assert (32768, 1536, 256) in shapes
    assert (32768, 1536, 6144) in shapes
    assert (32768, 6144, 1536) in shapes
    assert (32, 1536, 32768) in inventory(model, 16, 48)
    with pytest.raises(ValueError, match="dWeight"):
        inventory(model, 16, 17)


def test_failure_report_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="rank 3"):
        main(["--fp8", "--require-h100", "--report-dir", str(tmp_path)])
    report = json.loads((tmp_path / "rank-3.json").read_text())
    assert not report["passed"] and "CUDA" in report["error"]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason="FP8 GPU required")
@pytest.mark.parametrize("case", ["zero", "strided", "training"])
def test_real_fp8_gemms(case):
    trace = []
    run_case(16, 128, 256, torch.device("cuda"), torch.bfloat16, case, trace)
    assert [op["op"] for op in trace] == ["forward", "grad_input", "grad_weight"]
    assert all(op["passed"] for op in trace)
