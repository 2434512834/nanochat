from importlib.util import find_spec


def configure(model, args, device, *, required=True):
    positions = args.device_batch_size * model.config.sequence_len
    if model.loss_chunk_size:
        positions = min(positions, model.loss_chunk_size)
    enabled = (args.fused_ce == "on" and device.type == "cuda" and find_spec("triton") is not None
               and getattr(model.config, "text_profile", "native") != "qwen4"
               and positions * model.config.vocab_size < 2**31)
    if required and args.fused_ce == "on" and not enabled:
        raise ValueError("--fused-ce=on requires CUDA, Triton and a compatible loss chunk size")
    model.fused_softcap_ce = model.require_fused_ce = enabled
    return enabled
