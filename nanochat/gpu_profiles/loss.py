from importlib.util import find_spec
import os


def fused_ce_request(option=None):
    """Explicit training switches take precedence over the legacy environment switch."""
    if option is not None:
        return option
    value = os.getenv("NANOCHAT_FUSED_CE")
    if value in (None, "auto"):
        return None
    if value in ("1", "on"):
        return "on"
    if value in ("0", "off"):
        return "off"
    raise ValueError("NANOCHAT_FUSED_CE must be 0, 1, off, on, or auto")


def fused_softcap_available(config):
    return getattr(config, "text_profile", "native") not in ("qwen4", "minimind3") and find_spec("triton") is not None


def default_fused_softcap(config):
    return fused_ce_request() != "off" and fused_softcap_available(config)


def configure(model, args, device, *, required=True):
    positions = args.device_batch_size * model.config.sequence_len
    enabled = (args.fused_ce == "on" and device.type == "cuda" and fused_softcap_available(model.config)
               and 0 < positions * model.config.vocab_size < 2**31)
    if required and args.fused_ce == "on" and not enabled:
        raise ValueError("--fused-ce=on requires CUDA, Triton and a compatible loss shape")
    model.fused_softcap_ce = enabled
    model.require_fused_ce = required and enabled
    return enabled
