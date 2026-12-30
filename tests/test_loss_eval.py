import math
import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from eval.loss_eval import evaluate_bpb, evaluate_sft_metrics


class _ConstantLossModel:
    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, y, *, loss_reduction, document_ids=None):
        assert loss_reduction == "none"
        self.seen_document_ids = document_ids
        return torch.ones_like(y, dtype=torch.float32)


def test_bpb_rejects_empty_budget_and_global_zero_bytes():
    model = _ConstantLossModel()
    token_bytes = torch.tensor([0, 1], dtype=torch.int64)
    with pytest.raises(ValueError, match="at least one batch"):
        evaluate_bpb(model, [], 0, token_bytes)
    batch = [(torch.tensor([[0]]), torch.tensor([[-1]]))]
    with pytest.raises(ValueError, match="across all ranks"):
        evaluate_bpb(model, batch, 1, token_bytes)


def test_bpb_keeps_rank_with_zero_local_bytes_in_global_evaluation():
    model = _ConstantLossModel()
    batch = [(torch.tensor([[0]]), torch.tensor([[-1]]))]

    def add_other_rank(tensor, *, op):
        if tensor.dtype == torch.int64:
            tensor.add_(10)
        elif tensor.dtype == torch.float64:
            tensor.add_(2)

    def gather_success(output, status):
        output[:] = [status, status]

    with patch("eval.loss_eval.dist.is_initialized", return_value=True), \
         patch("eval.loss_eval.dist.get_world_size", return_value=2), \
         patch("eval.loss_eval.dist.all_gather_object", side_effect=gather_success), \
         patch("eval.loss_eval.dist.all_reduce", side_effect=add_other_rank):
        result = evaluate_bpb(model, batch, 1, torch.tensor([0, 1]))
    assert result == pytest.approx(2 / (10 * math.log(2)))


def test_bpb_preserves_boundaries_with_continuous_positions():
    model = _ConstantLossModel()
    document_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    batch = [(torch.tensor([[0, 0]]), torch.tensor([[1, -1]]), document_ids)]
    assert evaluate_bpb(model, batch, 1, torch.tensor([0, 1])) == pytest.approx(1 / math.log(2))
    assert model.seen_document_ids is document_ids


def test_bpb_accepts_noncontiguous_targets_and_token_losses():
    model = _ConstantLossModel()
    targets = torch.tensor([[1, 2], [1, -1], [2, 1]]).t()
    inputs = targets.clamp_min(0)
    assert not targets.is_contiguous()
    assert not torch.ones_like(targets).is_contiguous()
    result = evaluate_bpb(model, [(inputs, targets)], 1, torch.tensor([0, 1, 2]))
    assert result == pytest.approx(5 / (7 * math.log(2)))


def test_bpb_ignores_nonfinite_unscored_loss_but_rejects_scored_loss():
    class Model(_ConstantLossModel):
        def __init__(self, scored_nan):
            super().__init__()
            self.scored_nan = scored_nan

        def __call__(self, x, y, **kwargs):
            losses = torch.tensor([[1.0, float("nan")]])
            return losses.flip(1) if self.scored_nan else losses

    batch = [(torch.tensor([[0, 0]]), torch.tensor([[1, -1]]))]
    token_bytes = torch.tensor([0, 1])
    assert evaluate_bpb(Model(False), batch, 1, token_bytes) == pytest.approx(1 / math.log(2))
    with pytest.raises(ValueError, match="NaN or Inf at a scored target"):
        evaluate_bpb(Model(True), batch, 1, token_bytes)


def test_bpb_fails_all_ranks_for_remote_nonfinite_loss():
    model = _ConstantLossModel()
    batch = [(torch.tensor([[0]]), torch.tensor([[1]]))]

    calls = 0

    def remote_failure(output, status):
        nonlocal calls
        calls += 1
        output[:] = [status, status]
        if calls == 3:
            output[1] = (status[0], "ValueError: BPB evaluation has NaN or Inf at a scored target position",
                         *status[2:])

    with patch("eval.loss_eval.dist.is_initialized", return_value=True), \
         patch("eval.loss_eval.dist.get_world_size", return_value=2), \
         patch("eval.loss_eval.dist.all_gather_object", side_effect=remote_failure):
        with pytest.raises(ValueError, match="NaN or Inf at a scored target"):
            evaluate_bpb(model, batch, 1, torch.tensor([0, 1]))


@pytest.mark.parametrize("rows", [1, 3])
def test_bpb_accumulates_finite_losses_above_fp32_range(rows):
    class Model(_ConstantLossModel):
        def __call__(self, x, y, **kwargs):
            return torch.full_like(y, 3e38, dtype=torch.float32)

    inputs = torch.ones((1, 3 // rows), dtype=torch.long)
    bpb = evaluate_bpb(Model(), [(inputs, inputs)] * rows, rows, torch.tensor([0, 1]))
    assert bpb > torch.finfo(torch.float32).max
    assert bpb == pytest.approx(torch.tensor(3e38).item() / math.log(2), rel=1e-12)


class _FixedLogitsModel:
    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, *, document_ids=None, reset_document_positions=False):
        return torch.tensor([[[0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]])


def test_sft_metrics_report_text_and_stop_targets_separately():
    model = _FixedLogitsModel()
    batch = [(torch.tensor([[0, 1]]), torch.tensor([[1, 2]]), (0,), None)]
    result = evaluate_sft_metrics(model, batch, 1, torch.tensor([0, 1, 0]), 2)
    expected_ce = torch.nn.functional.cross_entropy(
        torch.tensor([[0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]), torch.tensor([1, 2]),
    ).item()
    assert result["bpb"] == pytest.approx(expected_ce / math.log(2), abs=1e-6)
    assert result["target_ce"] == pytest.approx(expected_ce, abs=1e-6)
    assert result["assistant_end_accuracy"] == 1.0
    assert result["assistant_end_count"] == 1
    assert result["valid_targets"] == 2
    assert result["valid_bytes"] == 1


@pytest.mark.parametrize("has_stop_targets", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sft_stop_accuracy_reduces_only_eos_rows(monkeypatch, has_stop_targets, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    logits = torch.zeros((2, 4, 5), device=device)
    predictions = torch.tensor([[1, 4, 3, 1], [0, 1, 2, 0]], device=device)
    logits.scatter_(-1, predictions.unsqueeze(-1), 4.0)
    y = torch.tensor([[1, 4, -1, 1], [-1, 1, 4, -1]], device=device)
    if not has_stop_targets:
        y = torch.where(y == 4, 1, y)
    stop_targets = y == 4
    expected_correct = ((logits.argmax(-1) == 4) & stop_targets).sum().item()
    expected_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 5), y.reshape(-1), ignore_index=-1,
    ).item()

    class Model:
        calls = 0

        def get_device(self):
            return torch.device(device)

        def __call__(self, x, **kwargs):
            self.calls += 1
            return logits

    reductions = []
    original_argmax = torch.Tensor.argmax

    def argmax(tensor, *args, **kwargs):
        reductions.append(tuple(tensor.shape))
        return original_argmax(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "argmax", argmax)
    model = Model()
    x = torch.zeros_like(y)
    batches = [
        (x, y, ((0, 5, 5),), None, y >= 0),
        (x, torch.full_like(y, -1), (), None, torch.zeros_like(y, dtype=torch.bool)),
    ]
    result = evaluate_sft_metrics(model, batches, 3, torch.tensor([0, 1, 0, 0, 0], device=device), 4)
    stop_count = int(stop_targets.sum().item())
    assert model.calls == 1
    assert reductions == [(stop_count, 5)]
    assert result["assistant_end_count"] == stop_count
    assert result["assistant_end_accuracy"] == (expected_correct / stop_count if stop_count else None)
    assert result["target_ce"] == pytest.approx(expected_loss, abs=1e-6)
    assert result["valid_targets"] == 5
    assert result["valid_bytes"] == (3 if has_stop_targets else 5)


def test_sft_metrics_reject_global_zero_targets():
    model = _FixedLogitsModel()
    batch = [(torch.tensor([[0, 1]]), torch.tensor([[-1, -1]]), (), None)]
    with pytest.raises(ValueError, match="across all ranks"):
        evaluate_sft_metrics(model, batch, 1, torch.tensor([0, 1, 0]), 2)


def test_sft_metrics_skips_fully_ignored_validation_placeholders():
    class CountingModel(_FixedLogitsModel):
        def __init__(self):
            self.calls = 0

        def __call__(self, x, **kwargs):
            self.calls += 1
            return super().__call__(x, **kwargs)

    model = CountingModel()
    full = (torch.tensor([[0, 1]]), torch.tensor([[1, 2]]),
            ((0, 5, 2),), None, torch.tensor([[True, False]]))
    empty = (torch.tensor([[0, 0]]), torch.tensor([[-1, -1]]),
             (), None, torch.zeros((1, 2), dtype=torch.bool))
    result = evaluate_sft_metrics(model, [full, empty, empty], 10_000,
                                  torch.tensor([0, 1, 0]), 2)
    assert model.calls == 1
    assert result["valid_targets"] == 2
    assert result["evaluated_examples"] == 1
    assert result["answer_mask_coverage_verified"] is True


def test_sft_metrics_rejects_invalid_ignored_target_even_without_forward():
    batch = [(torch.tensor([[0]]), torch.tensor([[-2]]), (), None)]
    with pytest.raises(ValueError, match="ignore index"):
        evaluate_sft_metrics(_FixedLogitsModel(), batch, 1,
                             torch.tensor([0, 1, 0]), 2)


def test_sft_metrics_reject_nonfinite_supervised_loss():
    class NonfiniteModel(_FixedLogitsModel):
        def __call__(self, x, **kwargs):
            logits = super().__call__(x, **kwargs)
            logits[0, 0, 1] = float("nan")
            return logits

    batch = [(torch.tensor([[0, 1]]), torch.tensor([[1, -1]]), (), None)]
    with pytest.raises(ValueError, match="NaN or Inf at a scored target"):
        evaluate_sft_metrics(NonfiniteModel(), batch, 1, torch.tensor([0, 1, 0]), 2)


def test_sft_metrics_count_unique_examples_tasks_and_answer_span():
    model = _FixedLogitsModel()
    exposures = ((0, 5, 2),)
    answer_mask = torch.tensor([[True, False]])
    example_batch = (torch.tensor([[0, 1]]), torch.tensor([[1, 2]]),
                     exposures, None, answer_mask)
    batch = [example_batch, example_batch]
    result = evaluate_sft_metrics(
        model, batch, 2, torch.tensor([0, 1, 0]), 2,
        task_for_index=lambda index: "copy" if index == 5 else "other",
    )
    assert result["coverage_verified"] is True
    assert result["evaluated_examples"] == 1
    assert result["task_counts"] == {"copy": 1}
    assert result["answer_mask_coverage_verified"] is True
    assert result["answer_target_count"] == 2
    assert result["answer_target_ce"] == pytest.approx(result["target_ce"], abs=1e-6)


def test_sft_metrics_marks_missing_answer_mask_as_unavailable():
    model = _FixedLogitsModel()
    batch = [(torch.tensor([[0, 1]]), torch.tensor([[1, 2]]),
              ((0, 5, 2),), None)]
    result = evaluate_sft_metrics(model, batch, 1, torch.tensor([0, 1, 0]), 2)
    assert result["answer_mask_coverage_verified"] is False
    assert result["answer_target_ce"] is None
    assert result["evaluated_examples"] == 1


def test_sft_metrics_rejects_answer_mask_on_ignored_target():
    model = _FixedLogitsModel()
    batch = [(torch.tensor([[0, 1]]), torch.tensor([[1, -1]]),
              ((0, 5, 1),), None, torch.tensor([[False, True]]))]
    with pytest.raises(ValueError, match="ignored target"):
        evaluate_sft_metrics(model, batch, 1, torch.tensor([0, 1, 0]), 2)


class _RankLossModel(_ConstantLossModel):
    def __init__(self, rank, nonfinite):
        super().__init__()
        self.rank = rank
        self.nonfinite = nonfinite

    def __call__(self, x, y, **kwargs):
        losses = super().__call__(x, y, **kwargs)
        if self.rank == 1 and self.nonfinite:
            losses[0, 0] = float("nan")
        return losses


class _RankLogitsModel(_FixedLogitsModel):
    def __init__(self, rank, nonfinite):
        self.rank = rank
        self.nonfinite = nonfinite

    def __call__(self, x, **kwargs):
        logits = super().__call__(x, **kwargs)
        if self.rank == 1 and self.nonfinite:
            logits[0, 0, 1] = float("nan")
        return logits


def _distributed_eval_failure_worker(rank, directory, store_uri, mode):
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    try:
        try:
            if mode.startswith("bpb"):
                batch = [(torch.tensor([[0]]), torch.tensor([[1]]))]
                if mode == "bpb_bad_batch" and rank == 1:
                    batch = [(torch.tensor([[0]]),)]
                elif mode == "bpb_bad_shape" and rank == 1:
                    batch = [(torch.tensor([[0]]), torch.tensor([[1, 1]]))]
                evaluate_bpb(_RankLossModel(rank, mode == "bpb_nonfinite"), batch, 1,
                             torch.tensor([0, 1]))
            else:
                y = torch.tensor([[1, -1]]) if mode == "sft_bad_mask" else torch.tensor([[1, 2]])
                mask = torch.tensor([[True, rank == 1]]) if mode == "sft_bad_mask" else torch.tensor([[True, False]])
                docs = torch.tensor([[0]]) if mode == "sft_bad_docs" and rank == 1 else None
                batch = [(torch.tensor([[0, 1]]), y,
                          ((0, rank, 1 if mode == "sft_bad_mask" else 2),), docs, mask)]
                evaluate_sft_metrics(_RankLogitsModel(rank, mode == "sft_nonfinite"),
                                     batch, 1, torch.tensor([0, 1, 0]), 2)
            error_text = None
        except ValueError as error:
            error_text = str(error)
        (Path(directory) / f"{mode}_rank_{rank}.json").write_text(
            json.dumps({"error": error_text}), encoding="utf-8",
        )
    finally:
        dist.destroy_process_group()


def _distributed_bpb_option_worker(rank, directory, store_uri, option):
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([[0]])
        y = torch.tensor([[1]])
        batches = [(x, y, {"batch_metrics": {"documents_started": 1}}, torch.zeros_like(x))]
        with pytest.raises(ValueError, match="ranks disagree on evaluation options") as error:
            evaluate_bpb(_RankLossModel(rank, False), batches, 1, torch.tensor([0, 1]),
                         return_details=(option != "details" or rank == 1),
                         context_bos_id=rank if option == "context" else None)
        (Path(directory) / f"bpb_option_rank_{rank}.txt").write_text(str(error.value), encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("option", ["details", "context"])
def test_two_rank_bpb_rejects_different_evaluation_options(tmp_path, option):
    mp.spawn(_distributed_bpb_option_worker,
             args=(str(tmp_path), (tmp_path / "gloo_bpb_options").as_uri(), option), nprocs=2, join=True)
    errors = [(tmp_path / f"bpb_option_rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert errors[0] == errors[1]


@pytest.mark.parametrize("mode,expected", [
    ("bpb_nonfinite", "NaN or Inf"),
    ("bpb_bad_batch", "BPB batches must contain"),
    ("bpb_bad_shape", "aligned 2D tensors"),
    ("sft_bad_mask", "ignored target positions"),
    ("sft_bad_docs", "document_ids must align"),
    ("sft_nonfinite", "NaN or Inf"),
])
def test_two_rank_evaluation_failures_are_shared_without_hanging(tmp_path, mode, expected):
    store = (tmp_path / f"gloo_{mode}").as_uri()
    mp.spawn(_distributed_eval_failure_worker, args=(str(tmp_path), store, mode),
             nprocs=2, join=True)
    for rank in range(2):
        result = json.loads((tmp_path / f"{mode}_rank_{rank}.json").read_text(encoding="utf-8"))
        assert "rank 1" in result["error"]
        assert expected in result["error"]


class _CollectiveLossModel(_ConstantLossModel):
    def __call__(self, x, y, **kwargs):
        peer_calls = torch.tensor(1)
        dist.all_reduce(peer_calls)
        assert peer_calls.item() == 2
        return super().__call__(x, y, **kwargs)


def _distributed_finite_bpb_worker(rank, directory, store_uri, expert_parallel):
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    try:
        model = _CollectiveLossModel() if expert_parallel else _ConstantLossModel()
        info = {"batch_metrics": {"documents_started": 1}}
        batches = [(torch.tensor([[0]]), torch.tensor([[rank + 1]]), info, None)] * (rank + 1)
        result = evaluate_bpb(model, batches, 10, torch.tensor([0, 1, 3]), return_details=True,
                              expert_parallel=expert_parallel)
        (Path(directory) / f"finite_rank_{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("expert_parallel", [False, True])
def test_two_rank_bpb_stops_after_uneven_iterator_exhaustion(tmp_path, expert_parallel):
    mp.spawn(_distributed_finite_bpb_worker, args=(str(tmp_path), (tmp_path / "finite_gloo").as_uri(), expert_parallel),
             nprocs=2, join=True)
    for rank in range(2):
        result = json.loads((tmp_path / f"finite_rank_{rank}.json").read_text(encoding="utf-8"))
        assert result["unique_documents"] == 3
        assert result["scored_bytes"] == 7
        assert result["max_batches"] == 2
        assert result["bpb"] == pytest.approx(3 / (7 * math.log(2)))


def _distributed_sparse_sft_worker(rank, directory, store_uri, expert_parallel):
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    try:
        class Model(_FixedLogitsModel):
            def __call__(self, x, **kwargs):
                if self.expert_parallel:
                    calls = torch.tensor(1)
                    dist.all_reduce(calls)
                    assert calls.item() == 2
                assert kwargs["document_ids"].shape == x.shape
                logits = super().__call__(x, **kwargs)
                if rank == 1:
                    logits[0, 1] = torch.tensor([0., 4., 0.])
                return logits

        x = torch.tensor([[0, 1]])
        docs = torch.zeros_like(x)
        stop_batch = (x, torch.tensor([[1, 2]]), ((0, rank * 10, 2),), docs,
                      torch.tensor([[True, False]]))
        empty = (x, torch.full_like(x, -1), (), docs, torch.zeros_like(x, dtype=torch.bool))
        batches = [empty, stop_batch]
        if rank == 1:
            no_stop = (x, torch.tensor([[1, 1]]), ((0, 11, 2),), docs,
                       torch.tensor([[True, True]]))
            batches = [no_stop, empty, stop_batch]
        model = Model()
        model.expert_parallel = expert_parallel
        result = evaluate_sft_metrics(model, batches, 10, torch.tensor([0, 1, 0]), 2,
                                      content_accuracy=True, isolate_conversations=True)
        (Path(directory) / f"sparse_sft_rank_{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("expert_parallel", [False, True])
def test_two_rank_sft_stop_counts_include_sparse_and_empty_local_batches(tmp_path, expert_parallel):
    mp.spawn(_distributed_sparse_sft_worker,
             args=(str(tmp_path), (tmp_path / "sparse_sft_gloo").as_uri(), expert_parallel), nprocs=2, join=True)
    expected_text_ce = torch.nn.functional.cross_entropy(
        torch.tensor([[0., 4., 0.]]), torch.tensor([1]),
    ).item()
    for rank in range(2):
        result = json.loads((tmp_path / f"sparse_sft_rank_{rank}.json").read_text(encoding="utf-8"))
        assert result["assistant_end_count"] == 2
        assert result["assistant_end_accuracy"] == 0.5
        assert result["content_token_count"] == 4
        assert result["content_span_count"] == 3
        assert result["content_token_accuracy"] == result["content_first_token_accuracy"] == 1.0
        assert result["valid_targets"] == 6
        assert result["valid_bytes"] == 4
        assert result["evaluated_examples"] == 3
        assert result["bpb"] == pytest.approx(expected_text_ce / math.log(2), abs=1e-6)
        assert result["target_ce"] == pytest.approx(expected_text_ce + 4 / 6, abs=1e-6)

def test_content_counts_exclude_padding_and_control_tokens_even_with_perfect_eos():
    class Model(_FixedLogitsModel):
        def __call__(self, x, **kwargs):
            predictions = torch.tensor([[2, 1, 2, 3, 1, 0, 2, 3, 3]])
            return torch.nn.functional.one_hot(predictions, 4).float()

    y = torch.tensor([[1, 1, -1, 3, 2, 0, 1, 2, 3]])
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2]])
    args = (Model(), [(torch.zeros_like(y), y, docs)], 1, torch.tensor([0, 1, 2, 0]), 3)
    default = evaluate_sft_metrics(*args)
    result = evaluate_sft_metrics(*args, content_accuracy=True)
    assert {k: result[k] for k in default} == default
    assert result["assistant_end_accuracy"] == 1.
    assert result["content_token_count"] == 5
    assert result["content_token_accuracy"] == 1 / 5
    assert result["content_span_count"] == 4
    assert result["content_first_token_accuracy"] == 0.


def test_bpb_prefix_buckets_reset_and_ignore_masked_targets():
    x = torch.ones((1, 800), dtype=torch.long)
    x[0, [0, 520]] = 0
    y = torch.ones_like(x)
    y[0, 256:260] = -1
    y[0, 519] = 0
    state = {"batch_metrics": {"documents_started": 2}}
    details = evaluate_bpb(_ConstantLossModel(), [(x, y, state, None)], 1,
                           torch.tensor([0, 1]), return_details=True, context_bos_id=0)
    assert details["prefix_loss"] == {
        "0": {"loss": 1.0, "targets": 512}, "256": {"loss": 1.0, "targets": 276},
        "512": {"loss": 1.0, "targets": 7},
    }
