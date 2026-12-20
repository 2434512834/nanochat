"""Audit the public QSA training evidence and local gradient-mode distinction.

This diagnostic does not claim that the Qwen3.8 predecessor's objective is the
unpublished Qwen4-35B-A3B training objective. It writes an explicit red gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from nanochat.attention.qsa import QwenSparseAttention
from nanochat.model_config import GPTConfig


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "outputs/qwen4_official_parity/qsa_training_report.json"
FP32_ATOL = 1e-5
FP32_RTOL = 1e-4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_mode_probe() -> dict:
    torch.manual_seed(20261220)
    base = dict(n_layer=4, n_embd=32, n_head=4, n_kv_head=2, sequence_len=16,
                text_profile="qwen4", qsa_budget=4, qsa_tie_policy="upstream")
    train = QwenSparseAttention(GPTConfig(**base, qsa_reference_graph=False), 3).eval()
    reference = QwenSparseAttention(GPTConfig(**base, qsa_reference_graph=True), 3).eval()
    reference.load_state_dict(train.state_dict(), strict=True)
    x = torch.randn(1, 8, 32)
    angle = torch.arange(8).float()[None, :, None, None] * 0.07
    cosine, sine = angle.cos(), angle.sin()
    proxy_output = train(x, (cosine, sine), (-1, 0), None)
    discrete_output = reference(x, (cosine, sine), (-1, 0), None)
    abs_error = (proxy_output.detach() - discrete_output.detach()).abs()
    close = torch.allclose(proxy_output, discrete_output, atol=FP32_ATOL, rtol=FP32_RTOL)
    proxy_grad = torch.autograd.grad(proxy_output.square().sum(), train.index_q.weight)[0]
    reference_grad = torch.autograd.grad(discrete_output.square().sum(), reference.index_q.weight,
                                         allow_unused=True)[0]
    return {
        "status": "PASS" if close and proxy_grad.abs().sum() > 0 and reference_grad is None else "FAIL",
        "scope": "Local mode distinction only; not official Qwen4 training parity",
        "device": str(x.device), "dtype": str(x.dtype), "shape": list(x.shape),
        "same_weights": True,
        "forward_max_abs_error": float(abs_error.max()),
        "forward_mean_abs_error": float(abs_error.mean()),
        "forward_max_rel_error": float((abs_error / discrete_output.detach().abs().clamp_min(1e-8)).max()),
        "predeclared_fp32_tolerance": {"atol": FP32_ATOL, "rtol": FP32_RTOL},
        "formal_training_proxy_index_q_gradient_l1": float(proxy_grad.detach().abs().sum()),
        "reference_discrete_topk_index_q_gradient": "None" if reference_grad is None else "present",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    probe = local_mode_probe()
    report = {
        "gate": "qwen4_qsa_training_gate",
        "status": "UNVERIFIED",
        "provenance": {
            "official_qwen4_source": "https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1199",
            "official_qwen4_model_card": "https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8",
            "published_precursor_report": "https://arxiv.org/html/2608.30320v1",
            "published_precursor": "Qwen3.8-Flash-Next; not evidence of exact Qwen4-35B-A3B training coefficients",
            "files_sha256": {
                str(path.relative_to(ROOT)): sha256(path)
                for path in (ROOT / "nanochat/attention/qsa.py",
                             ROOT / "scripts/qwen4_qsa_training_audit.py",
                             ROOT / "tests/test_qwen4_qsa_training_modes.py")
            },
        },
        "published_precursor_objective": {
            "stage_1": "Full-attention teacher: sum per-head softmax token attention, L1 normalize; max pool into complete key blocks, L1 normalize again; minimize KL(teacher || softmax(indexer scores)) across complete blocks.",
            "stage_2": "Select top-K complete blocks; renormalize the teacher on selected blocks; jointly train backbone and indexer with selected-block KL and LM loss.",
            "source_equations": ["17", "18", "20"],
        },
        "local_mode_probe": probe,
        "official_qwen4_objective": "UNVERIFIED",
        "official_indexer_weight_mapping": "UNVERIFIED: official weight shard not available to this audit",
        "official_index_selection_parity": "UNVERIFIED: no same-weight official comparison",
        "official_indexer_training_gradient_parity": "UNVERIFIED: official Qwen4 training loss/weights unavailable",
        "known_local_difference": "Formal nanochat training keeps a score surrogate (proxy - proxy.detach), while qsa_reference_graph=True follows public Transformers' discrete TopK LM-loss path. The latter has no LM-loss indexer gradient and must not replace formal training without a separate validated indexer objective.",
        "blockers": [
            "No published Qwen4-35B-A3B indexer auxiliary objective and coefficient confirmed",
            "No official Qwen4 indexer weight shard loaded and mapped",
            "No same-weight official selection or training-gradient comparison run",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gate": report["gate"], "status": report["status"],
                      "local_mode_probe": probe["status"], "report": str(args.output)}, ensure_ascii=False))
    # A local diagnostic pass must never turn the official QSA training gate
    # green. Reserve exit 2 for a gate whose required evidence is unverified.
    return 2 if probe["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
