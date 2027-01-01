import torch

from nanochat.attention.dense import LearnedRMSNorm, _affine_rms_norm
from nanochat.gpt import norm


def _normalize(x):
    if not torch.compiler.is_compiling():
        raise RuntimeError("--compile-rmsnorm=on but torch.compile did not run")
    return norm(x)


def _normalize_affine(x, weight, eps):
    if not torch.compiler.is_compiling():
        raise RuntimeError("--compile-rmsnorm=on but torch.compile did not run")
    return _affine_rms_norm(x, weight, eps)


def install(model):
    compiled = torch.compile(_normalize, fullgraph=True, dynamic=False)
    model.compiled_norm = compiled
    for block in model.transformer.h:
        block.compiled_norm = compiled
    learned = [module for module in model.modules() if isinstance(module, LearnedRMSNorm)]
    if learned:
        compiled_affine = torch.compile(_normalize_affine, fullgraph=True, dynamic=False)
        for module in learned:
            module.compiled_norm = compiled_affine
