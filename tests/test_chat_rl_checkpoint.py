"""RL exact-resume metadata and per-rank optimizer publication."""

from dataclasses import asdict
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from nanochat.common import resolve_precision_policy
from nanochat.checkpoint_manager import tokenizer_sha256
from nanochat.checkpoint_manager import (
    find_last_step, load_checkpoint_with_tokenizer, save_checkpoint,
)
from scripts.chat_rl_state import capture_training_rng, partition_view_fingerprint, validate_resume_state
from test_checkpoint_manager import checkpoint_weights_fixture, make_tokenizer, optimizer_fixture, small_config


PARTITION = {"version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
             "gsm8k": {"source_fingerprint": "a" * 64, "source_split": "train", "source_size": 13,
                       "train_stop": 12, "dev_start": 12, "dev_size": 1}}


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
        config = dict(
            init_source="sft", model_step=2, device_type="cpu", compute_dtype="float32",
            strict_fp32=False, attention_backend="sdpa", fair_packing=False,
            advantage="center", audit_logp=False, audit_logp_update=False, tools="off",
            num_epochs=1, device_batch_size=2, examples_per_step=4, num_samples=2,
            max_new_tokens=1, temperature=1.0, top_k=0, sampling_base_seed=42,
            rollout_context_len=None, eval_context_len=None, eval_max_new_tokens=1,
            eval_temperature=1.0, eval_top_k=50, eval_seed=42, eval_tools="off",
            embedding_lr=0.2, unembedding_lr=0.004, matrix_lr=0.02, weight_decay=0.0,
            adamw_weight_decay=None, init_lr_frac=0.05, eval_every=1, eval_examples=1,
            eval_samples=1, save_every=1, policy_probe_every=1, policy_probe_examples=1,
            max_no_signal_windows=16, validation_partition=PARTITION,
        )
        source = PARTITION["gsm8k"]["source_fingerprint"]
        train_identity = partition_view_fingerprint(source, PARTITION, "train")
        eval_identity = partition_view_fingerprint(source, PARTITION, "dev")
        metadata = {
            "model_config": dict(asdict(small_config(tokenizer)), compute_dtype="float32"),
            "chat_protocol": chat_protocol_record(),
            "precision_policy": resolve_precision_policy("cpu", "float32").as_dict(),
            "source_checkpoint_id": "b" * 32,
            "user_config": config,
            "run_identity": {"run_id": "c" * 32, "attempt_id": "d" * 32},
            "rl_resume": {
                "chat_binding": chat_resume_binding(tokenizer_sha256(tokenizer)),
                "format_version": 3, "step": 1,
                "attempt_step": 1, "successful_update_step": 1,
                "num_attempts": 3, "base_seed": 42,
                "config": config, "world_size": 2, "device_type": "cpu",
                "compute_dtype": "torch.float32", "attention_backend": "sdpa",
                "no_signal_windows": 0, "fair_packing": False, "run_id": "c" * 32,
                "policy_probe_sha256": "e" * 64,
                "data_fingerprint": train_identity,
                "eval_data_fingerprint": eval_identity,
                "eval_fingerprint_lineage_verified": True,
                "validation_partition": PARTITION,
                "source_sft_partition": PARTITION,
                "rank_states": rank_states,
            },
        }
        save_checkpoint(
            directory_name, 1, checkpoint_weights_fixture(tokenizer),
            optimizer_fixture(rank_marker=rank), metadata,
            rank=rank, tokenizer=tokenizer,
        )
        dist.barrier()
        assert find_last_step(directory_name, purpose="resume") == 1
        weights, optimizer, loaded, _ = load_checkpoint_with_tokenizer(
            directory_name, 1, "cpu", load_optimizer=True, rank=rank,
        )
        assert weights["smear_lambda"].tolist() == [1.0]
        assert optimizer["rank_marker"] == rank
        validate_resume_state(
            loaded["rl_resume"], step=1, world_size=2,
            num_attempts=3, examples_per_rank=2, data_fingerprint=train_identity,
            eval_data_fingerprint=eval_identity,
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
