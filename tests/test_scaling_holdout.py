import pytest

from nanochat.model_stats import LOGICAL_FLOPS_ESTIMATE
from scripts.scaling_law import analysis, frontier


def test_scaling_holdout_does_not_fit_held_out_scores():
    rows = {f"d{depth}-s{steps}": dict(params=100 * depth, tokens=1000 * steps,
                                      bpb=3 * depth ** -.3 * steps ** -.2)
            for depth in (2, 3, 4, 5) for steps in (1, 2)}
    spec = dict(holdout_depth=5, holdout_max_relative_error=.05)
    reference = analysis(rows, spec, False)
    assert reference["holdout"]["passed"]
    assert reference["holdout"]["trials"]["d5-s2"]["relative_error"] == pytest.approx(0)
    rows["d5-s2"]["bpb"] *= 1.5
    changed = analysis(rows, spec, False)
    assert changed["log_bpb_fit"] == reference["log_bpb_fit"]
    assert not changed["holdout"]["passed"]


def test_compute_frontier_requires_matching_estimates():
    rows = {name: dict(target_flops=100, estimated_flops=99, bpb=bpb)
            for name, bpb in (("reference", 2.0), ("candidate", 1.9))}
    assert frontier(rows, .02)["100"]["winner"] == "candidate"
    rows["candidate"]["flops_estimate"] = LOGICAL_FLOPS_ESTIMATE
    with pytest.raises(ValueError, match="common FLOPs estimate"):
        frontier(rows, .02)
    rows["reference"]["flops_estimate"] = LOGICAL_FLOPS_ESTIMATE
    assert frontier(rows, .02)["100"]["winner"] == "candidate"
