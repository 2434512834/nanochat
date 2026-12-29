"""Version gate for exact replay across changes in training execution."""

from nanochat.common import portable_precision


EXECUTION_VERSION_FIELD = "training_execution_version"
TRAINING_EXECUTION_VERSION = 1

# Values written by the retired implementations while their branches were idle.
_DISABLED_OPTIONS = {
    "recompute": "off",
    "activation_checkpointing": False,
    "mtp_block_attention": False,
    "loss_chunk_size": 0,
    "kd_chunk_size": 0,
    "rlvr_loss_chunk_size": 0,
    "sparse_loss_chunk_size": 0,
    "replay_chunk_size": 0,
    "sft_eval_chunk_size": 0,
    "lm_head_chunk_size": 0,
    "attention_chunk_size": 0,
    "attn_chunk_size": 0,
    "query_chunk_size": 0,
    "fa2_mode": "full",
    "fa2_chunk_size": 256,
}
_FORMER_QUERY_BLOCK_VARIANTS = frozenset((
    "gated-dsa+indexcache", "kda+dsa", "gdp+sparse-mqa", "kda+mla+dsa",
    "moba", "msa", "nsa", "csa+hca+swa", "h-transformer", "csa2", "longnet", "reformer",
))


def _options(record):
    return record if isinstance(record, dict) else {}


def _disabled_setting(name, value, options):
    if name == "fa2_chunk_size":
        # This tuning value was inert in full mode. Missing mode is ambiguous.
        return options.get("fa2_mode") == "full" and type(value) is int and value > 0
    expected = _DISABLED_OPTIONS[name]
    return type(value) is type(expected) and value == expected


def normalize_execution_options(options):
    """Remove only settings proven idle in a historical saved contract."""
    if not isinstance(options, dict):
        return options
    legacy = options.keys() & _DISABLED_OPTIONS.keys()
    for name in _DISABLED_OPTIONS:
        if name not in legacy:
            continue
        if not _disabled_setting(name, options[name], options):
            raise ValueError(f"Exact resume cannot use retired execution option {name}={options[name]!r}")
    return {name: value for name, value in options.items() if name not in legacy}


def normalize_stage_contract(contract):
    if not isinstance(contract, dict):
        return contract
    if contract.get("version") == 1:
        contract = dict(contract, version=2, precision=portable_precision(contract["precision"]))
    training = contract.get("training")
    if isinstance(training, dict) and isinstance(training.get("settings"), dict):
        settings = normalize_execution_options(training["settings"])
        contract = dict(contract, training=dict(training, settings=settings))
    return contract


def validate_training_execution(metadata, *, publishing=False):
    """Keep weight loads independent and reject ambiguous old optimizer trajectories."""
    user = _options(metadata.get("user_config"))
    parallel = _options(metadata.get("parallel"))
    policy = _options(metadata.get("training_policy"))
    sft = _options(_options(metadata.get("sft_resume")).get("config"))
    rl = _options(metadata.get("rl_resume"))
    rl_config = _options(rl.get("config"))
    stage = _options(_options(metadata.get("stage_resume")).get("contract"))
    stage_settings = _options(_options(stage.get("training")).get("settings"))
    continual = _options(_options(_options(metadata.get("continual")).get("contract")).get("config"))
    containers = (metadata, user, parallel, policy, sft, rl, rl_config, stage_settings, continual)
    marker = metadata.get(EXECUTION_VERSION_FIELD)
    if publishing or EXECUTION_VERSION_FIELD in metadata:
        if not publishing and (type(marker) is not int or marker != TRAINING_EXECUTION_VERSION):
            raise ValueError(f"Unknown training execution version {marker!r}")
        if any(options.keys() & _DISABLED_OPTIONS.keys() for options in containers):
            raise ValueError("Current training execution contains retired options")
        return

    for options in containers:
        normalize_execution_options(options)
    model = _options(metadata.get("model_config"))
    if (model.get("attention_variant") in _FORMER_QUERY_BLOCK_VARIANTS
            or model.get("dsa_top_k") is not None or model.get("qsa_budget") is not None):
        raise ValueError("Exact resume cannot verify the historical sparse attention query layout")

    packed = policy.get("independent_documents") or sft.get("isolate_conversations")
    stage_length = stage_settings.get("max_seq_len")
    length = sft.get("max_seq_len", user.get("max_seq_len", stage_length or model.get("sequence_len")))
    backend = sft.get("actual_attention_backend", policy.get("attention_backend"))
    if packed and type(length) is int and length > 8192 and backend != "fa2":
        raise ValueError("Exact resume cannot replay the historical packed SDPA attention above 8192 tokens")
