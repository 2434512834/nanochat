"""Version gate for exact replay across changes in training execution."""

EXECUTION_VERSION_FIELD = "training_execution_version"
TRAINING_EXECUTION_VERSION = 1
STAGE_RESUME_VERSION = 2

_RETIRED_OPTIONS = frozenset((
    "recompute", "activation_checkpointing", "mtp_block_attention", "loss_chunk_size",
    "kd_chunk_size", "rlvr_loss_chunk_size", "sparse_loss_chunk_size", "replay_chunk_size",
    "sft_eval_chunk_size", "lm_head_chunk_size", "attention_chunk_size", "attn_chunk_size",
    "query_chunk_size", "fa2_mode", "fa2_chunk_size",
))


def _options(record):
    return record if isinstance(record, dict) else {}


def continual_resume_config(config: dict) -> dict:
    """Read a historical disabled replay setting without mutating checkpoint metadata."""
    if "replay_chunk_size" not in config:
        return config
    size = config["replay_chunk_size"]
    if type(size) is not int or size != 0:
        raise ValueError("Continual checkpoint contains retired execution option replay_chunk_size")
    return {key: value for key, value in config.items() if key != "replay_chunk_size"}


def validate_training_execution(metadata, *, publishing=False):
    """Require the current execution contract for checkpoints with optimizer state."""
    marker = metadata.get(EXECUTION_VERSION_FIELD)
    if not publishing and (type(marker) is not int or marker != TRAINING_EXECUTION_VERSION):
        raise ValueError(f"Unsupported training execution version {marker!r}; expected {TRAINING_EXECUTION_VERSION}")
    user = _options(metadata.get("user_config"))
    parallel = _options(metadata.get("parallel"))
    policy = _options(metadata.get("training_policy"))
    sft = _options(_options(metadata.get("sft_resume")).get("config"))
    rl = _options(metadata.get("rl_resume"))
    rl_config = _options(rl.get("config"))
    stage = _options(_options(metadata.get("stage_resume")).get("contract"))
    if "stage_resume" in metadata:
        version = stage.get("version")
        if type(version) is not int or version != STAGE_RESUME_VERSION:
            raise ValueError(f"Unsupported stage resume version {version!r}; expected {STAGE_RESUME_VERSION}")
        if not isinstance(stage.get("attention"), dict):
            raise ValueError("Stage resume contract has no attention policy")
    stage_settings = _options(_options(stage.get("training")).get("settings"))
    continual = _options(_options(_options(metadata.get("continual")).get("contract")).get("config"))
    if not publishing:
        continual = continual_resume_config(continual)
    containers = (metadata, user, parallel, policy, sft, rl, rl_config, stage_settings, continual)
    retired = {name for options in containers for name in options.keys() & _RETIRED_OPTIONS}
    if retired:
        raise ValueError(f"Training execution contains retired options: {', '.join(sorted(retired))}")
