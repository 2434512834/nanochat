import pytest
import torch

from scripts.base import rtx3090_benchmark as benchmark


def settings(tmp_path, *extra):
    return benchmark.build_parser().parse_args([
        "--output", str(tmp_path / "report.json"),
        "--width", "96", "--head-dim", "8", "--layers", "2",
        "--vocab-size", "288", "--sequence-length", "16", "--local-window", "4",
        *extra,
    ])


@pytest.mark.parametrize(("target", "name", "capability", "memory_gib", "matches"), [
    ("3090", "NVIDIA GeForce RTX 3090", (8, 6), 24, True),
    ("4090", "NVIDIA GeForce RTX 4090", (8, 9), 24, True),
    ("4090", "NVIDIA GeForce RTX 4090 D", (8, 9), 24, False),
    ("4090", "NVIDIA GeForce RTX 4060 Ti", (8, 9), 16, False),
    ("4090", "NVIDIA GeForce RTX 4090", (8, 9), 16, False),
    ("a800", "NVIDIA A800-SXM4-80GB", (8, 0), 80, True),
    ("a800", "NVIDIA A100-SXM4-80GB", (8, 0), 80, False),
    ("a800", "NVIDIA A800 40GB Active", (8, 9), 40, False),
])
def test_benchmark_target_requires_actual_device(
    target, name, capability, memory_gib, matches,
):
    assert benchmark.matches_target(target, name, capability, memory_gib * 2**30) is matches


def test_grouped_qkv_keeps_the_same_canonical_initial_weights(tmp_path):
    args = settings(tmp_path, "--gqa-group-size", "3")
    model, _, _ = benchmark.make_model(args, "A", torch.device("cpu"), torch.float32)
    fused, _, _ = benchmark.make_model(args, "J", torch.device("cpu"), torch.float32)
    assert model.config.n_kv_head == fused.config.n_kv_head == 4
    torch.testing.assert_close(
        benchmark.canonical_tensors(model, "weight"),
        benchmark.canonical_tensors(fused, "weight"),
        atol=0,
        rtol=0,
    )
    assert benchmark.reference_case("muon_compile") == "muon"


def test_gqa_derives_legal_heads_from_the_benchmark_width(tmp_path):
    args = settings(tmp_path)
    model, origin, layout = benchmark.make_model(args, "gqa8", torch.device("cpu"), torch.float32)
    assert (model.config.n_head, model.config.n_kv_head) == (12, 6)
    _, reference_origin, reference_layout = benchmark.make_model(
        args, "gqa16", torch.device("cpu"), torch.float32,
    )
    assert origin == reference_origin == reference_layout
    assert layout != reference_layout
    with pytest.raises(ValueError, match="12 query heads are not divisible"):
        benchmark.make_model(args, "gqa2", torch.device("cpu"), torch.float32)


def test_paged_local_keeps_active_history_and_releases_closed_owners(tmp_path):
    args = settings(tmp_path, "--page-size", "4")
    model, _, _ = benchmark.make_model(args, "local1", torch.device("cpu"), torch.float32)
    with torch.inference_mode():
        report = benchmark.kv_probe(model.eval(), torch.arange(16).view(1, -1), args, model.get_device())
    assert report["local_layers"] == [0]
    assert report["prefill_parity"]["passed"] and report["decode_parity"]["passed"]
    assert report["window_crossed"] and report["leading_page_retained"]
    assert report["active_pages"][-1] == report["prefix_pages_before_eviction"] == 4
    assert report["prefix_entries_evicted"] == report["pages_during_reservation"] == 1
    assert report["prefix_pages_after_eviction"] == report["pages_after_close"] == 0


def test_comparison_surfaces_small_optimizer_update_divergence():
    reference = {"projection": torch.tensor([0.0, 1e-6])}
    candidate = {"projection": torch.tensor([0.0, 7e-6])}
    report = benchmark.comparison(reference, candidate, 2e-7, 2e-5)
    assert not report["passed"]
    assert report["max_abs"] == pytest.approx(6e-6)
    assert report["largest_component_difference"]["flat_index"] == 1


def test_first_adamw_step_checks_the_update_given_its_own_gradients():
    before = torch.tensor([0.43, -0.12, 0.02])
    gradient = torch.tensor([-7.391449e-11, 1e-6, -0.8])
    parameter = torch.nn.Parameter(before.clone())
    options = {"lr": 3e-4, "eps": 1e-8, "weight_decay": 0.01}
    optimizer = torch.optim.AdamW([parameter], foreach=False, **options)
    parameter.grad = gradient
    optimizer.step()
    delta = parameter.detach() - before
    inputs = {"weight": before}, {"weight": gradient}
    assert benchmark.compare_first_adamw_step(*inputs, {"weight": delta}, **options)["passed"]
    incorrect = delta.clone()
    incorrect[0] += 6e-6
    check = benchmark.compare_first_adamw_step(*inputs, {"weight": incorrect}, **options)
    assert not check["passed"]
    assert benchmark.evaluate_group({"A": {"status": "measured", "adamw_first_step": check}})
    candidate = {
        "status": "measured", "adamw_first_step": check,
        "parity": {"initial_and_batch_match": True, "loss_passed": True,
                   "gradient": {"passed": True}, "weight_delta": {"passed": True}},
    }
    assert benchmark.evaluate_group({"A": {"status": "unsupported"}, "J": candidate})
    assert not candidate["numeric_gate_passed"]


def test_result_checks_require_a_measured_baseline_and_matching_architecture_inputs():
    assert benchmark.evaluate_group({"A": {"status": "unsupported"}})
    common = {
        "status": "measured", "tokens_per_second": 1, "validation_loss": 1,
        "initial_source_sha256": "shared", "first_update_batch_sha256": "shared-batch",
    }
    group = {
        "A": common.copy(), "full": common.copy(),
        "local1": {**common, "first_update_batch_sha256": "different-batch"},
    }
    assert benchmark.evaluate_group(group)
    assert not group["local1"]["relative_to"]["initial_source_and_first_batch_match"]
