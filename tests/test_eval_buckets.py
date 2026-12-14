import math
import json
import sys
from datetime import timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.eval_buckets import evaluate_grouped_bpb, target_owners
from nanochat.loss_eval import evaluate_bpb


class _PositionLossModel:
    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, y, *, loss_reduction, document_ids=None,
                 reset_document_positions=False):
        assert loss_reduction == "none"
        return torch.arange(1, y.numel() + 1, dtype=torch.float32).reshape_as(y)


def test_target_attribution_uses_shifted_position_and_scored_mask(tmp_path):
    source = tmp_path / "source.parquet"
    pq.write_table(pa.table({"text": ["a", "中文"], "source_id": ["first", "second"],
                             "domain": ["math", None], "language": ["en", None]}), source)
    refs = [
        {"ref": [1, 0, 0, 0], "file": str(source), "row": 0,
         "start": 0, "placed_tokens": 3, "cropped_tokens": 0},
        {"ref": [1, 0, 0, 1], "file": str(source), "row": 0,
         "start": 3, "placed_tokens": 3, "cropped_tokens": 1},
    ]
    assert target_owners(refs, (1, 5)).tolist() == [[0, 0, 1, 1, 1]]
    x = torch.tensor([[0, 1, 1, 0, 2]])
    y = torch.tensor([[1, 1, -1, 2, 2]])
    document_ids = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.int32)
    report = evaluate_grouped_bpb(
        _PositionLossModel(), [(x, y, {"packed_refs": refs}, document_ids)], 1,
        torch.tensor([0, 1, 2]), reset_document_positions=True,
        language_map={"second": "zh"}, length_edges=(4,),
    )
    overall = report["overall"]
    assert overall["nll_nats"] == 12.0
    assert overall["scored_bytes"] == 6
    assert overall["target_count"] == 4
    assert overall["sample_count"] == 2
    assert overall["packing_cropped_documents"] == 1
    assert overall["bpb"] == pytest.approx(12 / (6 * math.log(2)))
    assert report["dimensions"]["length"]["0-3"]["nll_nats"] == 3.0
    assert report["dimensions"]["length"]["4+"]["nll_nats"] == 9.0
    assert report["dimensions"]["language"]["en"]["scored_bytes"] == 2
    assert report["dimensions"]["language"]["zh"]["scored_bytes"] == 4
    assert report["dimensions"]["domain"]["unknown"]["sample_count"] == 1
    assert report["truncation_scope"].startswith("packing_crop_only")


class _TinyTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend] + [int(document)] * (1 + int(document) % 3)
                for document in documents]


class _ConstantLossModel:
    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, y, *, loss_reduction, document_ids=None,
                 reset_document_positions=False):
        assert loss_reduction == "none"
        return torch.ones_like(y, dtype=torch.float32)


@pytest.mark.parametrize("independent", [False, True])
def test_real_packed_parquet_grouped_overall_matches_existing_bpb(tmp_path, independent):
    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table({"text": [str(number) for number in range(1, 12)],
                             "domain": ["arithmetic"] * 11}),
                   val / "data.parquet", row_group_size=4)
    tokenizer = _TinyTokenizer()
    args = (tokenizer, 1, 7, "val")
    options = dict(device="cpu", data_dir=tmp_path, buffer_size=2,
                   tokenizer_batch_size=2, independent_documents=independent)
    ordinary = tokenizing_distributed_data_loader_bos_bestfit(*args, report_eval_stats=True, **options)
    traced = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        *args, track_packed_refs=True, **options,
    )
    token_bytes = torch.tensor([0] + [1] * 20)
    model = _ConstantLossModel()
    details = evaluate_bpb(model, ordinary, 20, token_bytes, return_details=True)
    grouped = evaluate_grouped_bpb(model, traced, 20, token_bytes)
    assert grouped["overall"]["bpb"] == pytest.approx(details["bpb"], abs=1e-10)
    assert grouped["overall"]["documents_started"] == details["unique_documents"] == 11
    assert grouped["overall"]["scored_bytes"] == details["scored_bytes"] == sum(
        1 + number % 3 for number in range(1, 12)
    )
    assert grouped["dimensions"]["domain"]["arithmetic"]["scored_bytes"] == grouped["overall"]["scored_bytes"]
    assert grouped["dimensions"]["language"]["unknown"]["target_count"] == grouped["overall"]["target_count"]
    assert grouped["dimensions"]["length"]["16384+"]["bpb"] is None
    assert grouped["dimensions"]["length"]["16384+"]["sample_count"] == 0


def test_base_eval_breakdown_cli_publishes_checkpoint_bound_artifact(tmp_path, monkeypatch):
    from scripts import base_eval

    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table({"text": [str(number) for number in range(1, 12)],
                             "domain": ["arithmetic"] * 11}),
                   val / "data.parquet", row_group_size=4)
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    metadata = {
        "model_config": {"sequence_len": 7}, "step": 4,
        "checkpoint_dir": str(tmp_path / "base_checkpoints" / "d1"),
        "checkpoint_id": "a" * 32,
        "checkpoint_file_integrity": "sha256_model",
        "tokenizer": {"sha256": "b" * 64},
        "run_identity": {"run_id": "c" * 32, "attempt_id": "d" * 32},
    }
    monkeypatch.setattr(base_eval, "get_base_dir", lambda: str(output_root))
    monkeypatch.setattr(base_eval, "compute_init", lambda *_: (False, 0, 0, 1, torch.device("cpu")))
    monkeypatch.setattr(base_eval, "compute_cleanup", lambda: None)
    monkeypatch.setattr(base_eval, "load_model", lambda *_args, **_kwargs: (
        _ConstantLossModel(), _TinyTokenizer(), metadata,
    ))
    monkeypatch.setattr(base_eval, "get_token_bytes", lambda **_kwargs: torch.tensor([0] + [1] * 20))
    monkeypatch.setattr(sys, "argv", [
        "base_eval", "--eval=bpb", "--split=val", f"--dataset-path={tmp_path}",
        "--device-type=cpu", "--device-batch-size=1", "--split-tokens=7",
        "--packing-buffer-size=2", "--bpb-breakdown",
    ])
    base_eval.main()
    output_files = list((output_root / "base_eval").glob("base_model_000004_val_bpb_*.json"))
    assert len(output_files) == 1
    artifact = json.loads(output_files[0].read_text(encoding="utf-8"))
    assert artifact["overall"]["scored_bytes"] > 0
    assert artifact["checkpoint"]["checkpoint_id"] == "a" * 32
    assert artifact["checkpoint"]["run_identity"]["run_id"] == "c" * 32
    assert artifact["evaluation"]["data_fingerprint_sha256"]
    assert artifact["evaluation"]["evaluation_id"] in output_files[0].name


def test_remote_rank_failure_reaches_all_after_local_evaluation(monkeypatch):
    monkeypatch.setattr("nanochat.eval_buckets.dist.is_initialized", lambda: True)
    monkeypatch.setattr("nanochat.eval_buckets.dist.get_world_size", lambda: 2)

    def report_remote_failure(output, local):
        output[:] = [local, "FileNotFoundError: missing shard"]

    monkeypatch.setattr("nanochat.eval_buckets.dist.all_gather_object", report_remote_failure)
    batch = [(torch.tensor([[0]]), torch.tensor([[-1]]), {"packed_refs": []})]
    with pytest.raises(ValueError, match="missing shard"):
        evaluate_grouped_bpb(_ConstantLossModel(), batch, 1, torch.tensor([0, 1]))


def _gloo_grouped_failure_worker(rank, directory, store_uri, failure_stage):
    dist.init_process_group("gloo", init_method=store_uri, rank=rank,
                            world_size=2, timeout=timedelta(seconds=15))
    try:
        class Model:
            def __call__(self, x, y, *, loss_reduction):
                if rank == 1 and failure_stage == "model":
                    raise ValueError("rank one model failure")
                return torch.ones_like(y, dtype=torch.float32)

        if rank == 1 and failure_stage == "next":
            def failing_batches():
                raise OSError("rank one data failure")
                yield
            batches = failing_batches()
        else:
            target = 1 if rank == 1 and failure_stage == "attribution" else -1
            batches = [(torch.tensor([[0]]), torch.tensor([[target]]),
                        {"packed_refs": []})]
        try:
            evaluate_grouped_bpb(Model(), batches, 1, torch.tensor([0, 1]))
            result = "unexpected success"
        except ValueError as error:
            result = str(error)
        (Path(directory) / f"{failure_stage}_rank{rank}.txt").write_text(
            result, encoding="utf-8",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("failure_stage", ["next", "model", "attribution"])
def test_two_rank_local_failures_are_reported_to_both_ranks(tmp_path, failure_stage):
    store = (tmp_path / f"{failure_stage}_gloo_store").as_uri()
    mp.spawn(_gloo_grouped_failure_worker,
             args=(str(tmp_path), store, failure_stage), nprocs=2, join=True)
    expected = {"next": "rank one data failure", "model": "rank one model failure",
                "attribution": "without a source document"}[failure_stage]
    for rank in range(2):
        result = (tmp_path / f"{failure_stage}_rank{rank}.txt").read_text(encoding="utf-8")
        assert expected in result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_grouped_bpb_matches_cpu_on_reused_loader_buffers(tmp_path):
    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table({"text": [str(number) for number in range(1, 12)]}),
                   val / "data.parquet", row_group_size=4)
    tokenizer = _TinyTokenizer()

    def run(device):
        batches = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, 1, 7, "val", device=device, data_dir=tmp_path,
            tokenizer_batch_size=2, buffer_size=2, independent_documents=True,
            track_packed_refs=True,
        )
        return evaluate_grouped_bpb(
            _ConstantLossModel(), batches, 3,
            torch.tensor([0] + [1] * 20, device=device),
        )

    cpu, cuda = run("cpu"), run("cuda:0")
    assert cuda["overall"] == cpu["overall"]
    assert cuda["dimensions"] == cpu["dimensions"]


def test_grouped_val_loader_allows_empty_rank_without_changing_train_policy(tmp_path, monkeypatch):
    import nanochat.dataloader as dataloader

    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table({"text": ["1", "2"]}), val / "one_group.parquet",
                   row_group_size=2)
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 1, 1, 2))
    settings = dict(device="cpu", data_dir=tmp_path, buffer_size=2,
                    tokenizer_batch_size=2, track_packed_refs=True)
    with pytest.raises(ValueError, match="produced no rows"):
        next(tokenizing_distributed_data_loader_with_state_bos_bestfit(
            _TinyTokenizer(), 1, 4, "val", **settings,
        ))
    x, y, state = next(tokenizing_distributed_data_loader_with_state_bos_bestfit(
        _TinyTokenizer(), 1, 4, "val", allow_empty_eval_rank=True, **settings,
    ))
    assert x.shape == y.shape == (1, 4)
    assert torch.all(y == -1)
    assert state["packed_refs"] == []
    assert state["batch_metrics"]["dummy_no_valid_data"]
