import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.model_stats import (
    LEGACY_FLOPS_ESTIMATE,
    LOGICAL_FLOPS_ESTIMATE,
    lm_head_projection_positions,
)
from nanochat.training.compute import TrainingComputePlan


def make_model(**overrides):
    config = dict(sequence_len=8, n_layer=1, n_head=2, n_kv_head=1, n_embd=64,
                  vocab_size=65, window_pattern="L", text_profile="plain", compute_dtype="float32")
    with torch.device("meta"):
        return GPT(GPTConfig(**(config | overrides)))


@pytest.mark.parametrize(("architecture", "window", "pairs"), [
    ({}, -1, 36),
    ({"n_kv_head": 2}, -1, 36),
    ({"use_mla": True, "n_kv_head": 2, "text_profile": "native", "smear": True}, -1, 36),
    ({"attention_output_gate": True, "text_profile": "native", "smear": True}, -1, 36),
    ({"window_pattern": "S", "short_window": 2, "long_window": 8}, 2, 21),
])
def test_logical_attention_matches_causal_window(architecture, window, pairs):
    model = make_model(**architecture)
    # The last model layer uses full attention by design. Set the effective test window.
    model.window_sizes = [(window, 0)]
    legacy = model.estimate_flops()
    report = model.compute_estimate_report(formula=LOGICAL_FLOPS_ESTIMATE)
    assert report["layers"][0]["pairs"] == pairs
    assert report["breakdown"]["attention_products"] == 12 * 64 * pairs
    smear_at_first_position = 6 * 24 if model.config.text_profile == "native" else 0
    assert report["estimated_flops"] == 6 * model.num_matmul_params() * 8 + 12 * 64 * pairs - smear_at_first_position
    assert report["legacy_flops"] == legacy * 8
    legacy_report = model.compute_estimate_report()
    assert legacy_report["legacy_flops"] == legacy
    if model.config.text_profile == "plain":
        assert legacy_report["estimated_flops"] == legacy
    else:
        assert legacy_report["estimated_flops"] is None


@pytest.mark.parametrize(("window", "pairs"), [(-1, 51), (2, 36)])
def test_packed_documents_and_fixed_sparse_head(window, pairs):
    model = make_model(text_profile="native", smear=True)
    model.window_sizes = [(window, 0)]
    report = model.compute_estimate_report(
        formula=LOGICAL_FLOPS_ESTIMATE, batch_size=2, document_lengths=((2, 3, 3), (8,)),
        lm_head_positions=10, supervised_positions=7,
    )
    assert report["layers"][0]["pairs"] == pairs
    assert report["breakdown"]["lm_head"] == 6 * 10 * 128 * 64
    assert report["breakdown"]["other_projections"] == 6 * 2 * 7 * 24
    assert report["input_positions"] == 16
    assert report["supervised_positions"] == 7
    assert report["projection_width"] == 128 and report["vocabulary_size"] == 65
    with pytest.raises(ValueError, match="partition"):
        model.compute_estimate_report(formula=LOGICAL_FLOPS_ESTIMATE, document_lengths=((4, 3),))


@pytest.mark.parametrize(("targets", "capacity", "projected"), [(2, 4, 4), (4, 4, 4), (5, 4, 8), (5, 8, 8)])
def test_sparse_head_capacity_and_dense_fallback(targets, capacity, projected):
    assert lm_head_projection_positions(8, targets, capacity) == projected


@pytest.mark.parametrize(("options", "reason"), [
    ({"dsa_top_k": 4, "n_kv_head": 2, "text_profile": "native"}, "index_scoring"),
    ({"attention_variant": "gdn", "n_kv_head": 2, "text_profile": "native"}, "recurrent_state_update"),
])
def test_partial_estimates_cannot_fund_a_budget(options, reason):
    model = make_model(**options)
    report = model.compute_estimate_report(formula=LOGICAL_FLOPS_ESTIMATE)
    assert any(reason in item for item in report["unestimated"])
    assert report["known_flops"] > 0 and report["estimated_flops"] is None
    assert not report["eligible_for_cross_architecture_flops_ranking"]
    with pytest.raises(ValueError, match=reason):
        TrainingComputePlan(model, 8, None, LOGICAL_FLOPS_ESTIMATE)


def test_mtp_repeats_the_decoder_and_head_on_shorter_segment_prefixes():
    model = make_model(mtp_attention=True, text_profile="native")
    documents = ((2, 6), (8,))
    report = model.compute_estimate_report(formula=LOGICAL_FLOPS_ESTIMATE, batch_size=2,
                                           document_lengths=documents, mtp_depth=2)
    breakdown = report["breakdown"]
    assert breakdown["mtp_projections"] == 6 * 26 * model._linear_matmul_params(model.mtp_layer)
    assert breakdown["mtp_lm_head"] == 6 * 26 * 64 * 128
    assert breakdown["mtp_attention_products"] == 12 * 64 * (3 + 15 + 28 + 3 + 10 + 21)
    primary = model.compute_estimate_report(formula=LOGICAL_FLOPS_ESTIMATE)
    assert not primary["breakdown"]["mtp_projections"]


def test_moe_counts_routed_compute_globally_after_expert_partition():
    model = make_model(experts=4, expert_top_k=2, shared_expert=True, text_profile="native")
    report = model.compute_estimate_report(formula=LOGICAL_FLOPS_ESTIMATE)
    layer = model.transformer.h[0].mlp
    assert report["breakdown"]["router_projection"] == 6 * 8 * 64 * 4
    assert report["breakdown"]["routed_experts"] == 6 * 8 * 2 * model._linear_matmul_params(layer.experts[0])
    assert report["breakdown"]["shared_experts"] == 6 * 8 * model._linear_matmul_params(layer.shared)
    del layer.experts[2:]
    local = model.compute_estimate_report(formula=LOGICAL_FLOPS_ESTIMATE)
    assert local["estimated_flops"] == report["estimated_flops"]
    assert local["layers"][0]["routed_experts"] == dict(active=2, global_count=4, resident_count=2)


@pytest.mark.parametrize("formula", [LEGACY_FLOPS_ESTIMATE, LOGICAL_FLOPS_ESTIMATE])
def test_exact_budget_uses_warmup_tails_at_every_boundary(formula):
    model = make_model()
    plan = TrainingComputePlan(model, 16, "tokens:0=3,32=8", formula)
    early = 2 * (2 * plan.row_costs[3] + plan.row_costs[2])
    late = 2 * plan.row_costs[8]
    assert early < late
    assert plan.update_cost(1) == early and plan.update_cost(2) == late
    for step in range(1, 6):
        total = plan.total_cost(step)
        assert total == sum(plan.update_cost(i) for i in range(step))
        assert plan.budget_steps(total) == step
        assert plan.budget_steps(total - 1) == step - 1


def test_profiler_cross_checks_supported_matmul_events():
    from nanochat.attention_report import profile_attention_call

    model = GPT(GPTConfig(sequence_len=8, n_layer=1, n_head=2, n_kv_head=2, n_embd=64, vocab_size=65,
                          text_profile="plain", compute_dtype="float32", window_pattern="L"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    x, y = torch.ones(2, 3, requires_grad=True), torch.ones(3, 4, requires_grad=True)
    report = profile_attention_call(model, lambda: (x @ y).sum().backward(),
                                    requested="sdpa", logical_forward_flops=48)["profiler_matmuls"]
    assert report["operators"] == {"aten::mm": 48}
    assert report["covered_minus_logical_flops"] == 0
