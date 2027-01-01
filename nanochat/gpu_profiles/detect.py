"""识别 GPU 型号，并把 A100/A800 映射到同一套 SM80 优化配置。"""

from importlib import import_module
import re
import unicodedata

import torch

MODELS = ("4060", "3090", "4090", "5090", "a100", "a800", "h100")


def normalize(value):
    name = unicodedata.normalize("NFKC", value).strip().lower()
    name = re.sub(r"^(?:nvidia\s*)?(?:geforce\s*)?(?:(?:rtx|gtx)[ -]*)?", "", name)
    return re.sub(r"^4060\s*ti$", "4060", name)


def lookup(key):
    if key not in MODELS:
        raise ValueError(f"Unknown GPU profile {key}")
    if key in ("a100", "a800"):
        # Both names select the same SM80 implementation and FA2 default.
        from .ampere_sm80 import PROFILE
        return PROFILE
    return import_module(f"{__package__}.gpu_{key}").PROFILE


def resolve(request, name, capability):
    device_name = normalize(name)
    key = next((k for k in MODELS if re.match(rf"^{k}(?:\b|ti\b|_)", device_name)), None)
    if request != "auto" and request != key:
        raise ValueError(f"--gpu-model={request} does not match device {name!r}")
    if key is None:
        return None
    profile = lookup(key)
    if profile.sm != tuple(capability):
        raise ValueError(f"{name}: expected SM {profile.sm}, detected {capability}")
    return profile


def select(args, device, parser):
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    capability = torch.cuda.get_device_capability(device) if device.type == "cuda" else ()
    try:
        return resolve(getattr(args, "gpu_model", "auto"), name, capability)
    except ValueError as exc:
        parser.error(str(exc))
