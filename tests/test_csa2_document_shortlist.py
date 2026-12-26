"""Check packed CSA2 candidates against full-width, document-local stable sorting."""
import pytest
import torch

from nanochat.attention.csa2 import _cached_shortlist
from csa2_test_helpers import assert_shortlist_matches_reference


@pytest.mark.parametrize("length,count,queries", [
    (129, 4, 129), (130, 6, 1), (131, 8, 17), (132, 10, 2),
    (255, 126, 73), (256, 128, 256), (257, 66, 1), (513, 130, 19),
    (4096, 128, 7),
])
def test_document_shortlist_matches_full_history(length, count, queries):
    pos = torch.arange(length)
    # Offsets 1, 2 and 3 move group ends off the global four-token grid.
    # A row of singletons has no complete groups. The last row has only
    # one visible group, after a run of three-token documents.
    cuts = torch.zeros(length, dtype=torch.bool)
    cuts[[1, 6, 11, 12, 39, 41, 78, 107]] = True
    starts = torch.stack((
        torch.zeros_like(pos),
        pos,
        pos.clamp_max(1),
        torch.where(cuts, pos, 0).cummax(0).values,
        torch.where(pos < length - 9, pos // 3 * 3, length - 9),
    ))
    gen = torch.Generator().manual_seed(419)
    scores = torch.randint(-3, 4, (len(starts), queries, 2 * length), generator=gen).float()[..., ::2]
    scores[0, 0] = -torch.inf
    scores[1] = torch.inf
    scores[2, -1] = -0.
    scores[2, -1, ::2] = 0.
    scores[3, -1, :107] = torch.inf  # High scores from earlier documents must never leak.
    if length <= 256:
        scores[0, -1, 3:12:4] = torch.tensor([torch.nan, torch.inf, -torch.inf])

    # Build the reference from document identity, independently of prefix
    # length, compact column layout and padding sentinels.
    same_doc = starts[:, None, :] == starts[:, -queries:, None]
    ends = (pos - starts + 1) % 4 == 0
    visible = same_doc & ends[:, None, :] & (pos[-queries:, None] - pos >= 4)
    masked = scores.masked_fill(~visible, -torch.inf)
    before = scores.clone()
    actual = _cached_shortlist(scores, pos, count, starts)
    assert_shortlist_matches_reference(actual, masked, count)
    torch.testing.assert_close(scores, before, atol=0, rtol=0, equal_nan=True)
