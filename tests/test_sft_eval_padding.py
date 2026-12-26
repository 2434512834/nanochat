"""Finite SFT evaluation keeps the same documents, target counts and diagnostics."""

from copy import deepcopy

import pytest
import torch

from eval.loss_eval import evaluate_sft_metrics
from eval.task_supervision import describe
from nanochat.reasoning.protocol import REGION_IDS
from nanochat.supervised_loss import resolve_region_weights
from scripts.chat_sft_core import ConversationPacker


def _render(tokens):
    mask = [0] * (len(tokens) - 2) + [1, 1]
    regions = [REGION_IDS["ignore"]] * (len(tokens) - 2) + [REGION_IDS["answer"], REGION_IDS["end"]]
    return tokens, mask, regions, 0


def _packer(capacity, rows, **kwargs):
    sources = [[0, 1, 2, 0, 3, 4], [0, 3, 0, 2, 4], [0, 1, 3, 4]]
    return ConversationPacker(sources, _render, bos_token=0, row_capacity=capacity,
                              batch_size=rows, **kwargs)


def test_trim_preserves_original_batch_and_resume_accounting():
    packer = _packer(13, 4)
    original = next(packer)
    state, before = deepcopy(packer.state_dict()), deepcopy(original)
    batch = original.trim_eval_padding()
    assert batch.rows == [before.rows[0][:11], before.rows[1][:11]]
    assert batch.document_ids[0] == [0] * 6 + [1] * 5
    assert batch.rows[0][-1] == 4 and batch.masks[0][-1] == 1
    assert batch.region_ids[0][-1] == REGION_IDS["end"]
    assert batch.item_target_counts == (2, 2, 2)
    assert batch.trim_eval_padding() is batch
    assert original == before and packer.state_dict() == state
    assert next(packer, None) is None


def test_filled_batch_empty_rank_and_row_only_padding():
    full = next(_packer(11, 2))
    assert full.trim_eval_padding() is full
    assert next(_packer(11, 4)).trim_eval_padding() == full
    assert next(_packer(11, 4, rank=3, world_size=4), None) is None


class _Scorer:
    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, *, document_ids, control_level, reset_document_positions, logits_mode="all"):
        assert reset_document_positions
        assert torch.equal(document_ids.long(), control_level)
        self.shape = x.shape
        states = torch.nn.functional.one_hot(x.long(), num_classes=5).float()
        return states if logits_mode == "hidden" else self._project_logits(states)

    def _project_logits(self, states):
        return states.roll(1, -1)


def _metrics(packed, chunk_size):
    tokens = torch.tensor(packed.rows)
    x = tokens[:, :-1].int()
    y = tokens[:, 1:].masked_fill(~torch.tensor(packed.masks).bool()[:, 1:], -1)
    docs = torch.tensor(packed.document_ids)[:, :-1]
    regions = torch.tensor(packed.region_ids)[:, 1:]
    exposures = tuple(zip(packed.epoch_ids, packed.item_ids, packed.item_target_counts))
    dataset = [dict(inputs=size - 1, agent_supervision=None) for size in (6, 5, 4)]
    profile = describe(packed, dataset, str, None)
    batch = (x, y, exposures, docs, regions.eq(REGION_IDS["answer"]), regions, profile)
    model = _Scorer()
    metrics = evaluate_sft_metrics(
        model, [batch], 3, torch.tensor([0, 1, 1, 1, 0]), 4,
        task_for_index=str, task_diagnostics=True, content_accuracy=True,
        region_weights=resolve_region_weights("token_weighted", answer_weight=2.),
        control_codes=[1, 2, 3], reset_document_positions=True, eval_chunk_size=chunk_size,
    )
    return metrics, model.shape


@pytest.mark.parametrize("chunk_size", [0, 2])
def test_trim_matches_untrimmed_metrics_with_regions_and_control_codes(chunk_size):
    packed = next(_packer(13, 4))
    expected, full = _metrics(packed, chunk_size)
    observed, trimmed = _metrics(packed.trim_eval_padding(), chunk_size)
    assert full == (4, 12) and trimmed == (2, 10)
    assert observed == expected
    assert observed["valid_targets"] == 6 and observed["evaluated_examples"] == 3
    assert observed["assistant_end_count"] == observed["answer_target_count"] == 3
