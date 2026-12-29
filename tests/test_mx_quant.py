import pytest
import torch

from nanochat import checkpoint_manager as checkpoints
from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import detect, policy
from nanochat.inference import load_inference_model
from nanochat.model_config import bind_model_config
from nanochat.mx_quant import MXLinear, pack_fp4, unpack_fp4
from test_checkpoint_manager import make_tokenizer


def test_mx_qat_selects_compatible_gpu_kernels():
    from argparse import Namespace

    profile = detect.resolve("auto", "NVIDIA GeForce RTX 4060 Ti", (8, 9))
    _, switches = policy.resolve(Namespace(), profile, 4, mx_qat=True)
    assert switches["cuda_graph"] == switches["grouped_gemm"] == switches["moe_fusion"] == "off"
    with pytest.raises(ValueError, match="grouped-gemm"):
        policy.resolve(Namespace(grouped_gemm="on"), profile, 4, mx_qat=True)


def test_fp4_scale_rounding_and_odd_width():
    row = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, -5., 6.] + [0.] * 24 + [24.])
    packed, scales = pack_fp4(row)
    assert scales.flatten().tolist() == [127, 129]
    assert packed[0, :4].tolist() == [0x20, 0x42, 0x64, 0x7e]
    expected = torch.tensor([0., 1., 1., 2., 2., 4., -4., 6.] + [0.] * 24 + [24.])
    torch.testing.assert_close(unpack_fp4(packed, scales, len(row), torch.float32), expected)


@pytest.mark.parametrize("device_name", ("cpu", "cuda"))
@pytest.mark.parametrize("experts", (0, 4))
def test_mx_training_checkpoint_and_packed_generation(tmp_path, monkeypatch, device_name, experts):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device_name)
    monkeypatch.setattr(checkpoints, "get_base_dir", lambda: str(tmp_path))
    tok = make_tokenizer()
    config = GPTConfig(sequence_len=8, vocab_size=tok.get_vocab_size(), n_layer=1,
                       n_head=2, n_kv_head=2, n_embd=32, ffn_hidden_dim=35,
                       ffn_activation="swiglu", compute_dtype="float32", mx_qat=True, experts=experts)
    model = GPT(config).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    ids = torch.tensor([[1, 2, 3, 4]], device=device)
    model(ids[:, :-1], ids[:, 1:]).backward()
    ffn = model.transformer.h[0].mlp
    projections = [expert.c_proj for expert in ffn.experts] if experts else [ffn.c_proj]
    gradients = [projection.weight.grad for projection in projections]
    assert all(grad.isfinite().all() for grad in gradients)
    assert any(grad.abs().max() > 0 for grad in gradients)
    optimizer.step()
    model.eval()

    directory = tmp_path / checkpoints.CHECKPOINT_FAMILIES["base"] / "tiny"
    directory.mkdir(parents=True)
    checkpoints.save_checkpoint(directory, 1, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    options = dict(model_tag="tiny", step=1, attention_backend="sdpa", inference_dtype="float32",
                   diagnostic_checkpoint=True)
    unpacked, _, _ = load_inference_model("base", device, **options)
    packed, _, meta = load_inference_model("base", device, packed_mx=True, **options)
    ffn = unpacked.transformer.h[0].mlp
    assert isinstance((ffn.experts[0] if experts else ffn).c_fc, MXLinear)
    report = meta["inference_weights"]
    assert len(report["mx_packed_layers"]) == 3 * (experts or 1)
    assert sum(name.endswith(".c_gate") for name in report["mx_packed_layers"]) == (experts or 1)
    assert report["parameter_bytes_after"] + report["mx_packed_buffer_bytes"] < report["parameter_bytes_before"]
    with torch.inference_mode():
        torch.testing.assert_close(packed(ids), unpacked(ids), rtol=0, atol=0)
        if experts:
            candidate, _, meta = load_inference_model("base", device, packed_mx=True, moe_skip_empty=True, **options)
            assert meta["inference_weights"]["moe_skip_empty"]
            torch.testing.assert_close(candidate(ids[:, :1]), packed(ids[:, :1]), rtol=0, atol=0)
