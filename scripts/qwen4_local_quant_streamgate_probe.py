"""Compare HF and nanochat four-stream gates using identical Strata-derived weights.

This is a quantized-derived module probe, not official BF16 checkpoint parity.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

from nanochat.residual import StreamGate


ROOT = Path(__file__).resolve().parents[1]
PACK = Path("/mnt/d/Python/Strata/Data/models/qwen4-35b-a3b/main/compact/pack")
CONFIG = ROOT / "outputs/qwen4_official_parity/reference_metadata/config.json"
OUTPUT = ROOT / "outputs/qwen4_official_parity/local_quant_streamgate_probe.json"
PREFIX = "blk.0.hc_attn_"


def main() -> int:
    index = {}
    for line in (PACK / "index.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split()
            index[fields[0]] = (int(fields[3]), int(fields[4]))
    def tensor(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        offset, length = index[name]
        with (PACK / "dense.bin").open("rb") as stream:
            stream.seek(offset)
            data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"Truncated packed tensor {name}")
        value = torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape).clone()
        return value

    config = Qwen4MoeTextConfig(**json.loads(CONFIG.read_text())["text_config"])
    official = Qwen4MoeTextGatedResidual(config).to(torch.bfloat16).eval()
    local = StreamGate(config.hidden_size).to(torch.bfloat16).eval()
    width = config.hc_count * config.hidden_size
    norm = tensor(PREFIX + "norm.weight", (config.hc_count, config.hidden_size), torch.float32)
    down = tensor(PREFIX + "down.weight", (config.hc_lowrank, width), torch.bfloat16)
    up = tensor(PREFIX + "up.weight", (width, config.hc_lowrank), torch.bfloat16)
    inject = tensor(PREFIX + "inject.weight", (config.hc_count, width), torch.bfloat16)
    with torch.no_grad():
        official.hc_norm.weight = nn.Parameter(norm.flatten() - 1)
        official.input_mix_weight_down.weight.copy_(down)
        official.input_mix_weight_up.weight.copy_(up)
        official.block_inject_weight.weight.copy_(inject)
        local.scale = nn.Parameter(norm)
        local.down.weight.copy_(down)
        local.up.weight.copy_(up)
        local.inject.weight.copy_(inject)
        torch.manual_seed(1427)
        streams = torch.randn(1, 3, config.hc_count, config.hidden_size).to(torch.bfloat16)
    official_input = streams.flatten(-2).detach().clone().requires_grad_()
    local_input = streams.detach().clone().requires_grad_()
    ref_read, _, ref_gate = official(official_input)
    got_read, got_gate = local(local_input)
    def compare(reference: torch.Tensor, actual: torch.Tensor) -> dict:
        diff = (reference.float() - actual.float()).abs()
        return {"shape": list(reference.shape), "dtype": str(reference.dtype),
                "max_abs_error": diff.max().item(), "mean_abs_error": diff.mean().item(),
                "different_elements": int((diff != 0).sum().item()),
                "within_predeclared_bf16_tolerance": bool(torch.allclose(reference, actual, atol=0.005, rtol=0.01))}
    read = compare(ref_read, got_read)
    gate = compare(ref_gate, got_gate.squeeze(-1))
    (ref_read.float().square().mean() + ref_gate.float().square().mean()).backward()
    (got_read.float().square().mean() + got_gate.float().square().mean()).backward()
    gradients = {
        "input": compare(official_input.grad.reshape_as(local_input), local_input.grad),
        "norm": compare(official.hc_norm.weight.grad.reshape_as(local.scale), local.scale.grad),
        "down": compare(official.input_mix_weight_down.weight.grad, local.down.weight.grad),
        "up": compare(official.input_mix_weight_up.weight.grad, local.up.weight.grad),
        "inject": compare(official.block_inject_weight.weight.grad, local.inject.weight.grad),
    }
    status = "PASS" if (read["within_predeclared_bf16_tolerance"] and
                        gate["within_predeclared_bf16_tolerance"] and
                        all(row["within_predeclared_bf16_tolerance"] for row in gradients.values())) else "FAIL"
    report = {"scope": "local Strata-derived weights, four-stream gate primitive only",
              "status": status, "official_bf16_checkpoint_parity": "UNVERIFIED",
              "model": "Qwen/Qwen4-35B-A3B", "weight_source": str(PACK / "dense.bin"),
              "seed": 1427, "read": read, "injection_gate": gate,
              "loss_definition": "mean(read.float()**2) + mean(injection_gate.float()**2)",
              "gradients": gradients}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "read": read, "injection_gate": gate,
                      "gradient_max_abs": {name: row["max_abs_error"] for name, row in gradients.items()}}))
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
