import json

import pytest
import torch

from nanochat.fp8 import Float8Linear, convert_to_float8_training, preflight_float8_training
from nanochat.gpt import GPT, GPTConfig, TiedOutput
from nanochat.gpu_profiles.fp8 import eligible_linear, enable
from scripts.fp8_preflight import inventory, main, run_case
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser


def test_speedrun_shapes():
    args = base_parser().parse_args(["--depth=24", "--device-batch-size=16", "--fp8"])
    model = preview_model(args, 32768, "bfloat16")
    shapes = inventory(model, args.device_batch_size)
    assert "lm_head" in shapes[32768, 1536, 32768]
    assert (32768, 1536, 256) in shapes
    assert "transformer.h.0.mlp.c_gate" in shapes[32768, 1536, 4352]
    assert "transformer.h.0.mlp.c_proj" in shapes[32768, 4352, 1536]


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


def tied_model(device):
    with torch.device(device):
        model = GPT(GPTConfig(sequence_len=16, vocab_size=128, n_layer=1, n_head=2, n_kv_head=2,
                              n_embd=128, ffn_hidden_dim=256, text_profile="plain", compute_dtype="bfloat16",
                              embedding_precision="C", tie_word_embeddings=True, window_pattern="L"))
        model.init_weights()
    return model


def test_tied_weight_stays_at_its_owner_under_generic_fp8_conversion():
    model = tied_model("cpu")
    keys = model.state_dict().keys()
    weight = model.transformer.wte.weight
    assert not eligible_linear(model.lm_head, "lm_head")
    convert_to_float8_training(model)
    assert isinstance(model.transformer.h[0].attn.c_q, Float8Linear)
    assert isinstance(model.lm_head, TiedOutput) and model.lm_head.weight is weight
    assert model.state_dict().keys() == keys
    optimizer = model.setup_optimizer(matrix_optimizer="adamw")
    assert sum(param is weight for group in optimizer.param_groups for param in group["params"]) == 1


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason="FP8 GPU required")
def test_tied_fp8_optimizer_resume_and_reject_finite_inaccurate_gradient(tmp_path, monkeypatch):
    import nanochat.fp8 as fp8

    def start(model):
        enable(model, "cuda", "tensorwise", lambda text: None)
        return model.setup_optimizer(matrix_optimizer="adamw")

    model = tied_model("cuda")
    optimizer = start(model)
    ids = torch.arange(16, device="cuda")[None]

    def step(m, opt):
        opt.zero_grad(set_to_none=True)
        loss = m(ids, ids.roll(-1, dims=1))
        loss.backward()
        opt.step()
        return loss.detach()

    step(model, optimizer)
    path = tmp_path / "checkpoint.pt"
    torch.save((model.state_dict(), optimizer.state_dict()), path)
    expected = step(model, optimizer)

    resumed = tied_model("cuda")
    weights, state = torch.load(path, weights_only=True)
    resumed.load_state_dict(weights)
    resumed_optimizer = start(resumed)
    resumed_optimizer.load_state_dict(state)
    assert resumed.lm_head.weight is resumed.transformer.wte.weight
    torch.testing.assert_close(step(resumed, resumed_optimizer), expected, rtol=0, atol=0)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)

    compare = fp8.compare_float8_linear

    def inaccurate(layer, activations):
        report = compare(layer, activations)
        report["grad_weight"]["rms_relative"] = 0.5
        return report

    monkeypatch.setattr(fp8, "compare_float8_linear", inaccurate)
    with pytest.raises(RuntimeError, match="grad_weight: rms_relative=.*exceeded threshold"):
        preflight_float8_training(resumed, "cuda", torch.bfloat16)
