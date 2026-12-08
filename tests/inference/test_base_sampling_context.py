import pytest

from chat.engine import fit_bos_sample


@pytest.mark.parametrize(
    "tokens,context,requested,expected",
    [
        ([0, *range(1, 25)], 32, 16, ([0, *range(1, 25)], 8)),
        ([0, 1, 2, 3, 4], 3, 16, ([0, 3, 4], 1)),
        ([0, 1], 1, 16, ([0], 1)),
        ([0], 32, 128, ([0], 32)),
        ([0, 1], 32, 4, ([0, 1], 4)),
    ],
)
def test_diagnostic_sampling_fits_trained_context(tokens, context, requested, expected):
    fitted, budget = fit_bos_sample(tokens, context, requested)
    assert (fitted, budget) == expected
    assert len(fitted) + budget - 1 <= context
