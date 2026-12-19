from importlib.util import find_spec


def configure(model, args, device):
    model.require_fused_ce = args.fused_ce == "on"
    model.fused_softcap_ce = model.require_fused_ce and find_spec("triton") is not None
    positions = args.device_batch_size * model.config.sequence_len
    if model.loss_chunk_size:
        positions = min(positions, model.loss_chunk_size)
    enabled = (device.type == "cuda" and model.fused_softcap_ce
               and positions * model.config.vocab_size < 2**31)
    if args.fused_ce == "on" and not enabled:
        raise ValueError("--fused-ce=on requires CUDA, Triton and a compatible loss chunk size")
    return enabled
