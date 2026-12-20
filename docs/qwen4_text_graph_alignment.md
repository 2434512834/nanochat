# Qwen4 text computation graph alignment

Reference: [Qwen4-35B-A3B text configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) and the [Transformers Qwen4 MoE implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py). This audit concerns the text decoder only. Published inference code does not specify the complete pretraining objective, including any auxiliary indexer training loss.

## Gates fixed before numeric comparison

All official comparisons use identical FP32 weights and inputs, disable dropout, and compare tensors before any sampling. Shape and execution order must match exactly. Per-module outputs, each decoder layer output, and final logits must satisfy `atol=1e-5, rtol=1e-4`; scalar loss must satisfy `atol=1e-5`; parameter and input gradients must satisfy `atol=1e-4, rtol=1e-3`. The local full prefill, chunked prefill, and token decode outputs must satisfy `atol=2e-5, rtol=2e-4` for the same prompt and weights. Report maximum absolute and relative errors alongside pass/fail. These tolerances are for FP32 only.

## Required reference configuration

The text reference uses four gated streams, a repeating three-GDN/one-QSA layer schedule, QSA groups of four tokens, the Qwen4 SwiGLU/MoE path, second-layer bigram/trigram PLE, and an independent MTP layer where that auxiliary objective is tested. In nanochat the corresponding options are explicit: `text_profile=qwen4`, `qwen_gated_streams=True`, `qsa_budget=2048` for the published selection budget, `qsa_tie_policy=upstream`, and the selected MoE/PLE/MTP options. `qsa_reference_graph=True` is a diagnostic option that removes the local indexer score surrogate from the LM-loss gradient; normal training retains that surrogate until a separately validated indexer training objective exists.

## Current gate interpretation

A local forward-versus-cache check verifies internal consistency only. It does not count as a pass against Transformers. A comparison with independently initialized weights also cannot establish numeric parity: weights must be explicitly mapped and checked by name and shape before comparing hidden states, logits, loss, or gradients. An unavailable reference runtime, an unmapped parameter, or a skipped official comparison leaves the corresponding gate **unpassed**.

## WSL results (2026-12-20)

| Gate | Evidence | Result |
| --- | --- | --- |
| Hyper-Connection read/write formulas and gradients | `tests/test_qwen4_residual_parity.py` | Passed on tested FP32 shapes using independent reference expressions. |
| Embedding, residual, final mixer, and raw LM-head order | `tests/test_qwen4_residual_parity.py` | Passed local execution-order and bypass checks. |
| GDN recurrence, QSA compressed index and selected attention, including gradients | `tests/test_qwen4_attention_formula.py` | Passed on tested FP32 short and compact-path shapes against public-formula expressions. |
| PLE convolution initialization | `tests/test_qwen4_ple_init.py` | Passed; convolution starts at zero as in the public reference. |
| Raw-logit cross-entropy and gradients | `tests/test_qwen4_residual_parity.py` | Passed local equivalence to direct cross-entropy of the LM head. The Qwen4 path disables the CUDA softcap fused-loss route. |
| Full prefill, chunked prefill, token decode | `tests/test_qwen4_local_path_gate.py` | Passed on a 4-layer GDN/QSA+MoE+PLE+four-stream model. Maximum hidden absolute error `1.30e-8`; maximum logit absolute error `4.47e-8`. Maximum reported relative error was `0.00244` at a near-zero hidden value; the predefined elementwise `atol + rtol × |reference|` gate passed. |
| Official Transformers same-weight layer outputs, logits, loss, and gradients | Requires a parameter name/packing map and a runnable official Qwen4 reference | **Unpassed.** Local formula tests and local cache consistency do not establish this gate. |

The public Qwen4 model uses separate or differently fused projections in several modules. For example, local GDN combines Q/K/V while its gate and decay projections are separate; local QSA keeps query and output gate projections separate. A same-weight comparison needs an explicit, checked split/concatenation map. The local `qwen4` state dictionary also retains frozen nanochat-only parameters for checkpoint compatibility. They are bypassed by the Qwen4 forward graph but must be excluded or accounted for during official weight mapping.

`scripts/qwen4_official_parity_gate.py` now aggregates six official evidence reports and keeps absent numerical comparisons `UNVERIFIED`; it does not itself compute parity. An isolated, pinned Python 3.12 / Transformers 5.26.0 / PyTorch 2.11.0+cu126 reference environment has passed offline CPU and CUDA smoke checks. Those smoke checks do not use official checkpoint weights. See [official numerical parity status](qwen4_official_numerical_parity.md) for the current evidence and blockers.

Integrated command in WSL: `.venv/bin/python -m pytest -q tests/test_qwen4_residual_parity.py tests/test_qwen4_attention_formula.py tests/test_qwen4_ple_init.py tests/test_qwen4_local_path_gate.py tests/test_text_profiles.py` — **20 passed** on CPU/CUDA where parameterized. This result includes local checks and public-formula checks; the official same-weight gate above remains unpassed.

