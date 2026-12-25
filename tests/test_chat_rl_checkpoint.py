"""RL exact-resume metadata and per-rank optimizer publication."""

from dataclasses import asdict
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from nanochat.checkpoint_manager import tokenizer_sha256
from nanochat.checkpoint_manager import (
    find_last_step, load_checkpoint_with_tokenizer, save_checkpoint,
)
from scripts.chat_rl_state import capture_training_rng, validate_resume_state
from test_checkpoint_manager import make_tokenizer, small_config


PARTITION = {"version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
             "gsm8k": {"source_fingerprint": "a" * 64, "train_stop": 2}}


def _save_and_restore_rl_rank(rank: int, directory_name: str, rendezvous: str):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        tokenizer = make_tokenizer()
        local_state = {"rank": rank, "local_example_cursor": 2,
                       "rng": capture_training_rng("cpu")}
        rank_states = [None, None]
        dist.all_gather_object(rank_states, local_state)
        metadata = {
            "model_config": asdict(small_config(tokenizer)),
            "chat_protocol": chat_protocol_record(),
            "rl_resume": {
                "chat_binding": chat_resume_binding(tokenizer_sha256(tokenizer)),
                "format_version": 3, "step": 1,
                "attempt_step": 1, "successful_update_step": 1,
                "num_attempts": 3, "base_seed": 42,
                "data_fingerprint": "fixture",
                "eval_data_fingerprint": "validation",
                "eval_fingerprint_lineage_verified": True,
                "validation_partition": PARTITION,
                "source_sft_partition": PARTITION,
                "rank_states": rank_states,
            },
        }
        save_checkpoint(
            directory_name, 1, {"weight": torch.tensor([1.0])},
            {"state": {}, "param_groups": [], "rank_marker": rank}, metadata,
            rank=rank, tokenizer=tokenizer,
        )
        dist.barrier()
        assert find_last_step(directory_name, purpose="resume") == 1
        weights, optimizer, loaded, _ = load_checkpoint_with_tokenizer(
            directory_name, 1, "cpu", load_optimizer=True, rank=rank,
        )
        assert weights["weight"].tolist() == [1.0]
        assert optimizer["rank_marker"] == rank
        validate_resume_state(
            loaded["rl_resume"], step=1, world_size=2,
            num_attempts=3, examples_per_rank=2, data_fingerprint="fixture",
            eval_data_fingerprint="validation",
            validation_partition=PARTITION,
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_rl_checkpoint_publishes_and_restores_optimizer_and_cursor(tmp_path):
    directory = tmp_path / "rl"
    rendezvous = tmp_path / "rendezvous"
    mp.spawn(_save_and_restore_rl_rank, args=(str(directory), str(rendezvous)),
             nprocs=2, join=True)
    assert (directory / "model_000001.pt").exists()
    assert (directory / "optim_000001_rank0.pt").exists()
    assert (directory / "optim_000001_rank1.pt").exists()
    assert (directory / "meta_000001.json").exists()
