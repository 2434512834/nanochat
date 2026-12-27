"""Protect the existing Base/SFT entrypoints from the A25 research probes."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nanochat.gpu_profiles.graph import graph_blocker
from nanochat.gpu_profiles.execution import configure
from nanochat.gpu_profiles.gpu_4060 import PROFILE
from nanochat.gpu_profiles.policy import resolve
from nanochat.training_config import DEFAULT_VOCAB_SIZE
from scripts.model_scale import preview_model
from scripts.training_cli import GQA_KV_HEADS, base_parser, sft_parser


def test_native_base_resolves_to_gqa_and_preserves_defaults():
    args = base_parser().parse_args([])
    assert args.attention is None
    assert args.attention_backend is None
    assert args.cuda_graph is None  # Base delegates to the hardware profile.
    assert not args.compile_graph_model
    assert args.independent_documents is None
    assert not hasattr(args, "reset_document_positions")
    assert (args.embedding_lr, args.unembedding_lr, args.matrix_lr) == (0.3, 0.008, 0.02)
    assert (args.weight_decay, args.muon_ns_steps, args.gdn_qkv_split) == (0.28, 5, "whole")
    assert GQA_KV_HEADS == {"gqa-2": 2, "gqa-4": 4}
    assert DEFAULT_VOCAB_SIZE == 32768
    model = preview_model(args, DEFAULT_VOCAB_SIZE, "bfloat16")
    assert model.config.n_kv_head == 2
    assert model.config.dsa_top_k is None
    assert model.config.attention_variant is None


def test_document_dsa_is_rejected_by_graph_admission():
    args = base_parser().parse_args(["--attention=dsa"])
    args.independent_documents = True
    model = SimpleNamespace(
        config=SimpleNamespace(attention_variant=None, dsa_top_k=128, qsa_budget=None),
        attention_backend="sdpa",
        transformer=SimpleNamespace(h=[SimpleNamespace(attn=SimpleNamespace(full_sequence_backend="torch"))]),
    )
    assert graph_blocker(model, args, torch.device("cuda"), False) == (
        "hybrid attention requires continuous input and a full-sequence backend"
    )
    assert (PROFILE.attention, PROFILE.optimizations.cuda_graph) == ("fa2", True)
    resolved, _ = resolve(args, PROFILE, experts=0)
    with pytest.raises(ValueError, match="hybrid attention requires continuous input"):
        configure(model, resolved, torch.device("cuda"), False)


def test_sft_inherits_base_and_has_no_attention_experiment_selector():
    parser = sft_parser()
    defaults = parser.parse_args([])
    assert (defaults.init_source, defaults.model_tag, defaults.model_step, defaults.resume_step) == (
        "base", None, None, None,
    )
    assert (defaults.load_optimizer, defaults.attention_backend, defaults.cuda_graph) == (1, None, "on")
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--attention=dsa"])
    assert exc.value.code == 2


def test_production_source_has_no_a25_probe_dependency():
    root = Path(__file__).resolve().parents[1]
    for directory in ("nanochat", "scripts"):
        for path in (root / directory).rglob("*.py"):
            assert "a25_dsa_validation" not in path.read_text(encoding="utf-8"), path
