"""Audit-only CUDA comparisons using production Linear and optimizer functions."""

import json
from pathlib import Path
import sys

import torch

from nanochat.optim import MuonAdamW
from scripts.fp8_numerics import (OUTPUTS, SCENARIOS, eligible_shapes, error_stats,
                                  load_model_config, make_case, run_variant)


root = Path(sys.argv[1])
config = load_model_config(root / "model-config.json")
device = torch.device("cuda:0")
torch.set_float32_matmul_precision("highest")
cases = []
relative_limit = 0.005
cosine_minimum = 0.9999
for shape_index, shape in enumerate(eligible_shapes(config)):
    for scenario_index, scenario in enumerate(SCENARIOS):
        seed = 42 + shape_index * 1_000_003 + scenario_index * 9_176
        args = make_case(config.sequence_len, shape["in_features"], shape["out_features"],
                         scenario, seed=seed, device=device)
        eager = run_variant(*args, "fp8_eager")
        compiled = run_variant(*args, "fp8_compile")
        errors = {name: error_stats(compiled[name], eager[name]) for name in OUTPUTS}
        cases.append({**shape, "scenario": scenario, "errors": errors,
                      "within_limit": all(row["nonfinite"] == 0 and row["rms_relative"] <= relative_limit
                                          and row["cosine"] >= cosine_minimum for row in errors.values())})

muon = []
generator = torch.Generator(device=device).manual_seed(20261215)
for width, height in ((config.n_embd, config.n_embd), (config.n_embd, config.ffn_hidden_dim),
                      (config.ffn_hidden_dim, config.n_embd)):
    initial = torch.rand((height, width), generator=generator, device=device) * 0.02 - 0.01
    grads = [torch.randn(initial.shape, generator=generator, device=device) * 0.001 for _ in range(6)]
    variants = []
    for use_bf16 in (False, True):
        weight = torch.nn.Parameter(initial.clone())
        opt = MuonAdamW([dict(kind="muon", params=[weight], lr=0.02, momentum=0.95, ns_steps=5,
                              beta2=0.9, weight_decay=0., use_bf16=use_bf16)])
        for grad in grads:
            weight.grad = grad.clone()
            opt.step()
        variants.append((weight.detach() - initial, opt.state[weight]))
    fp32, bf16 = variants
    muon.append({"shape": [height, width], "update_error": error_stats(bf16[0], fp32[0]),
                 "momentum_error": error_stats(bf16[1]["momentum_buffer"], fp32[1]["momentum_buffer"]),
                 "second_moment_error": error_stats(bf16[1]["second_momentum_buffer"],
                                                    fp32[1]["second_momentum_buffer"])})

weights = torch.nn.Parameter(torch.ones(4, device=device))
optimizer = torch.optim.AdamW([weights], lr=0.01)
scaler = torch.amp.GradScaler("cuda", init_scale=1024)
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = weights.pow(2).sum()
scaler.scale(loss * float("inf")).backward()
scaler.unscale_(optimizer)
scaler.step(optimizer)
scaler.update()
unchanged = torch.equal(weights.detach(), torch.ones_like(weights)) and not optimizer.state
optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = weights.pow(2).sum()
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
scaler.step(optimizer)
scaler.update()

(root / "kernel-pairs.json").write_text(json.dumps({
    "eager_compile_limits": {"rms_relative": relative_limit, "cosine_minimum": cosine_minimum},
    "fp8_eager_vs_compile": cases, "muon_bf16_vs_fp32": muon,
    "fp16_generic_scaler": {"overflow_left_weights_and_state_unchanged": unchanged,
                            "finite_gradient_updated": bool((weights < 1).all()), "ending_scale": scaler.get_scale()},
}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
