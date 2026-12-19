"""Cross-rank train data checks using a real CPU/Gloo process group."""

import json
import multiprocessing as mp
import os
from datetime import timedelta
from pathlib import Path
import time
import traceback

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch.distributed as dist

from nanochat import dataloader


class SyntheticTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend] + [token] * (1 + token % 8) for token in map(int, documents)]


def _gloo_config_worker(rank, init_file, data_dir, result_dir, case):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    result = {"rank": rank, "outcome": "unexpected", "continued": False}
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
            timeout=timedelta(seconds=20),
        )
        try:
            seed = 99 if case == "different_seed" and rank == 1 else 42
            loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
                SyntheticTokenizer(), 2, 6, "train", tokenizer_batch_size=2,
                device="cpu", buffer_size=4, data_dir=data_dir, shuffle_seed=seed,
                row_group_cache_bytes=1024 if case == "different_text_cache" and rank == 1 else 0,
            )
            try:
                state = next(loader)[2]
            finally:
                loader.close()
            result["loader_seed"] = state["config"]["shuffle_seed"]
            assert state["config"]["rank"] == rank

            if rank == 1 and case == "different_algorithm":
                state["config"]["shuffle_algorithm"] = "another_algorithm"
            if rank == 1 and case == "different_dataset":
                state["config"]["dataset_signature"] = "another_dataset"
            if rank == 1 and case == "different_manifest":
                state["config"]["manifest_signature"] = "another_manifest"
            if rank == 1 and case == "different_token_cache":
                state["config"]["token_cache_fingerprint"] = "another_cache"
            if rank == 1 and case == "different_target_policy":
                state["config"]["independent_documents"] = True
            if (case == "missing_one" and rank == 1) or case == "missing_both":
                del state["config"]["shuffle_seed"]
            if case == "missing_config" and rank == 1:
                del state["config"]

            try:
                if case == "local_loader_error":
                    dataloader.raise_if_distributed_loader_error(
                        "synthetic bad row" if rank == 1 else None,
                        "training loader failed",
                    )
                else:
                    dataloader.assert_distributed_train_loader_consistent(state)
            except (ValueError, RuntimeError) as exc:
                result.update(outcome="error", message=str(exc))
            else:
                result.update(outcome="ok", continued=True)
        finally:
            dist.destroy_process_group()
    except BaseException:
        result.update(outcome="unexpected", traceback=traceback.format_exc())
    Path(result_dir, f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")


def _run_gloo_case(tmp_path, case):
    train = tmp_path / "data" / "train"
    train.mkdir(parents=True)
    for name, documents in (("first", range(1, 16)), ("second", range(16, 26))):
        table = pa.table({"text": [str(document) for document in documents]})
        pq.write_table(table, train / f"{name}.parquet", row_group_size=5)

    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_gloo_config_worker,
            args=(rank, str(tmp_path / "gloo_init"), str(train.parent), str(tmp_path), case),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 45
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        assert all(not process.is_alive() for process in processes), "Gloo ranks did not finish"
        assert all(process.exitcode == 0 for process in processes)
        results = [
            json.loads((tmp_path / f"rank{rank}.json").read_text(encoding="utf-8"))
            for rank in range(2)
        ]
        assert [result["rank"] for result in results] == [0, 1]
        assert all(result["outcome"] != "unexpected" for result in results), results
        return results
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


@pytest.mark.skipif(os.name == "nt" or not dist.is_gloo_available(),
                    reason="CPU/Gloo process test runs under Linux/WSL")
@pytest.mark.parametrize(("case", "field"), [
    ("same_seed", None),
    ("different_seed", "shuffle_seed"),
    ("different_algorithm", "shuffle_algorithm"),
    ("different_dataset", "dataset_signature"),
    ("different_manifest", "manifest_signature"),
    ("different_token_cache", "token_cache_fingerprint"),
    ("different_text_cache", "row_group_cache_bytes"),
    ("different_target_policy", "independent_documents"),
    ("local_loader_error", "synthetic bad row"),
    ("missing_one", "shuffle_seed"),
    ("missing_both", "shuffle_seed"),
    ("missing_config", "dataset_signature"),
])
def test_distributed_train_loader_config(tmp_path, case, field):
    results = _run_gloo_case(tmp_path, case)
    assert [result["loader_seed"] for result in results] == (
        [42, 99] if case == "different_seed" else [42, 42]
    )
    if field is None:
        assert [result["outcome"] for result in results] == ["ok", "ok"]
        assert all(result["continued"] for result in results)
    else:
        assert [result["outcome"] for result in results] == ["error", "error"]
        assert not any(result["continued"] for result in results)
        assert results[0]["message"] == results[1]["message"]
        assert field in results[0]["message"]
        if case == "different_seed":
            assert "rank 0=42" in results[0]["message"]
            assert "rank 1=99" in results[0]["message"]
