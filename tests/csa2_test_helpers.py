"""Full-width ranking reference for CSA2 shortlist tests."""

import torch


def assert_shortlist_matches_reference(actual, masked_scores, count):
    expected = masked_scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
    by_position = expected.sort(-1).values
    ranked, shortlist, valid, short_valid = actual
    assert torch.equal(ranked, expected)
    assert torch.equal(shortlist, by_position)
    assert torch.equal(valid, masked_scores.gather(-1, expected).isfinite())
    assert torch.equal(short_valid, masked_scores.gather(-1, by_position).isfinite())
