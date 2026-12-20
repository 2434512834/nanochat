"""Official BF16 layer-0 four-stream primitive vs nanochat using pinned HTTP ranges.

Partial tensor ranges establish a module probe only. Full-checkpoint parity
still requires every complete official shard to pass SHA256 verification.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import torch
from torch import nn
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

from nanochat.residual import StreamGate
from scripts.qwen4_weight_mapping_gate import read_safetensors_header


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "outputs/qwen4_official_parity"
METADATA = ARTIFACTS / "reference_metadata"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PREFIX = "model.language_model.layers.0.attn_hyper_connection."
FIELDS = {
    "norm": "hc_norm.weight", "down": "input_mix_weight_down.weight",
    "up": "input_mix_weight_up.weight", "inject": "block_inject_weight.weight",
}


def fetch_tensor(key: str, index: dict) -> tuple[torch.Tensor, dict]:
    shard = index["weight_map"][key]
    header, header_size = read_safetensors_header(METADATA / f"{shard}.header.bin")
    info = header[key]
    if info["dtype"] != "BF16":
        raise TypeError(f"Unexpected official dtype for {key}")
    begin, end = info["data_offsets"]
    start, stop = 8 + header_size + begin, 8 + header_size + end - 1
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/{shard}"
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop}"})
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read(end - begin + 1)
                if response.status != 206 or len(data) != end - begin:
                    raise RuntimeError(f"Invalid range response for {key}")
            break
        except (OSError, RuntimeError):
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    value = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(info["shape"]).clone()
    return value, {"key": key, "shard": shard, "range": [start, stop],
                   "shape": info["shape"], "dtype": info["dtype"],
                   "sha256_range_bytes": hashlib.sha256(data).hexdigest()}


def main() -> int:
    index = json.loads((METADATA / "model.safetensors.index.json").read_text())
    values, evidence = {}, {}
    for field, suffix in FIELDS.items():
        values[field], evidence[field] = fetch_tensor(PREFIX + suffix, index)
    config = Qwen4MoeTextConfig(**json.loads((METADATA / "config.json").read_text())["text_config"])
    official = Qwen4MoeTextGatedResidual(config).to(torch.bfloat16).eval()
    local = StreamGate(config.hidden_size).to(torch.bfloat16).eval()
    with torch.no_grad():
        official.hc_norm.weight.copy_(values["norm"])
        official.input_mix_weight_down.weight.copy_(values["down"])
        official.input_mix_weight_up.weight.copy_(values["up"])
        official.block_inject_weight.weight.copy_(values["inject"])
        local.scale = nn.Parameter((1 + values["norm"].float()).reshape(4, 2048), requires_grad=False)
        local.down.weight.copy_(values["down"])
        local.up.weight.copy_(values["up"])
        local.inject.weight.copy_(values["inject"])
        torch.manual_seed(1427)
        streams = torch.randn(1, 3, 4, 2048).to(torch.bfloat16)
        ref_read, _, ref_gain = official(streams.flatten(-2))
        got_read, got_gain = local(streams)
    def metrics(ref: torch.Tensor, got: torch.Tensor) -> dict:
        diff = (ref.float() - got.float()).abs()
        return {"shape": list(ref.shape), "dtype": str(ref.dtype), "max_abs_error": diff.max().item(),
                "mean_abs_error": diff.mean().item(), "different_elements": int((diff != 0).sum()),
                "within_predeclared_bf16_tolerance": bool(torch.allclose(ref, got, atol=0.005, rtol=0.01))}
    read, gain = metrics(ref_read, got_read), metrics(ref_gain, got_gain.squeeze(-1))
    status = "PASS" if read["within_predeclared_bf16_tolerance"] and gain["within_predeclared_bf16_tolerance"] else "FAIL"
    report = {"scope": "official BF16 layer-0 four-stream primitive only", "status": status,
              "full_checkpoint_parity": "UNVERIFIED", "revision": REVISION, "input_seed": 1427,
              "source_ranges": evidence, "read": read, "injection_gate": gain}
    output = ARTIFACTS / "official_streamgate_range_probe.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "read": read, "injection_gate": gain}))
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
