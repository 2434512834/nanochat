"""Validate the SFT source partition and rank state of an RL checkpoint."""

from nanochat.chat_protocol import RL_RESUME_VERSION


def matching_sft_validation_partition(record: dict, expected: dict) -> dict:
    if (
        not isinstance(record, dict)
        or record.get("version") != expected.get("version")
        or record.get("shuffle_seed") != expected.get("shuffle_seed")
        or record.get("holdout_fraction") != expected.get("holdout_fraction")
        or record.get("gsm8k") != expected.get("gsm8k")
    ):
        raise ValueError("SFT checkpoint does not prove the matching GSM8K train/dev holdout")
    return record


def validate_resume_state(
    state: dict,
    *,
    step: int,
    world_size: int,
    num_attempts: int,
    examples_per_rank: int,
    data_fingerprint: str,
    eval_data_fingerprint: str,
    validation_partition: dict,
) -> bool:
    """Validate an exact-resume boundary under the isolated dev protocol."""
    if not isinstance(state, dict) or state.get("format_version") != RL_RESUME_VERSION:
        raise ValueError("RL checkpoint predates the isolated train/dev protocol and cannot resume exactly")
    if state.get("validation_partition") != validation_partition:
        raise ValueError("RL checkpoint train/dev partition differs from this launch")
    matching_sft_validation_partition(state.get("source_sft_partition"), validation_partition)
    attempt = state.get("attempt_step")
    successful = state.get("successful_update_step")
    if (
        type(attempt) is not int
        or type(successful) is not int
        or not 0 <= successful <= attempt <= num_attempts
        or attempt != step
        or state.get("step") != step
    ):
        raise ValueError("RL checkpoint attempt and successful-update counters disagree")
    if state.get("num_attempts") != num_attempts:
        raise ValueError("RL checkpoint attempt budget differs from this launch")
    if state.get("data_fingerprint") != data_fingerprint:
        raise ValueError("RL training data fingerprint differs from checkpoint")
    base_seed = state.get("base_seed")
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("RL checkpoint sampling base seed is invalid")
    rank_states = state.get("rank_states")
    if not isinstance(rank_states, list) or len(rank_states) != world_size:
        raise ValueError("RL checkpoint rank states do not match world size")
    for rank, item in enumerate(rank_states):
        if (
            not isinstance(item, dict)
            or item.get("rank") != rank
            or item.get("local_example_cursor") != attempt * examples_per_rank
            or not isinstance(item.get("rng"), dict)
        ):
            raise ValueError(f"RL checkpoint data/RNG state is invalid for rank {rank}")
    if not isinstance(eval_data_fingerprint, str) or not eval_data_fingerprint:
        raise ValueError("RL validation data fingerprint is invalid")
    saved_eval = state.get("eval_data_fingerprint")
    if not isinstance(saved_eval, str) or not saved_eval:
        raise ValueError("RL checkpoint has no validation data fingerprint")
    if saved_eval != eval_data_fingerprint:
        raise ValueError("RL validation data fingerprint differs from checkpoint")
    if state.get("eval_fingerprint_lineage_verified") is not True:
        raise ValueError("RL checkpoint evaluation fingerprint lineage marker must be verified")
    return True
