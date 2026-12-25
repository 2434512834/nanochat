"""Rank-bound RNG snapshots for BASE."""
import hashlib
import json


def _digest(payload):
    raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def capture_base_rng(device, rank):
    from scripts.chat_sft_core import capture_training_rng
    snapshot = capture_training_rng(device)
    state = dict(rank=rank, cpu=snapshot["torch_cpu"], cuda=snapshot["torch_cuda"],
                 python=snapshot["python"], numpy=snapshot["numpy"])
    return dict(state, sha256=_digest(state))


def _unpack(state, rank):
    fields = {"rank", "cpu", "cuda", "python", "numpy", "sha256"}
    if (not isinstance(state, dict) or set(state) != fields or type(state["rank"]) is not int
            or state["rank"] != rank):
        raise ValueError(f"Missing or misaligned BASE RNG state for rank {rank}")
    if _digest({k:v for k,v in state.items() if k != "sha256"}) != state["sha256"]:
        raise ValueError(f"BASE RNG checksum mismatch for rank {rank}")
    return dict(torch_cpu=state["cpu"], torch_cuda=state["cuda"],
                python=state["python"], numpy=state["numpy"])


def validate_base_rng(loop, ranks, *, requires_cuda):
    """Reject malformed snapshots before selecting a step. Do not consume any RNG."""
    states = loop.get("torch_rng_states")
    version = loop.get("rng_version")
    if type(version) is not int or version != 2:
        raise ValueError("Unsupported BASE RNG version")
    if not isinstance(states, list) or len(states) != len(ranks):
        raise ValueError("BASE RNG states must cover every optimizer rank")
    from scripts.chat_sft_core import validate_training_rng_snapshot
    for rank, state in enumerate(states):
        validate_training_rng_snapshot(_unpack(state, rank), requires_cuda=requires_cuda)


def restore_base_rng(state, device, rank):
    """The caller has checked all ranks before this device-local restore."""
    from scripts.chat_sft_core import restore_training_rng
    restore_training_rng(_unpack(state, rank), device)
    return True
