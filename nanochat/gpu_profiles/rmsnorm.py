import torch

from nanochat.gpt import norm


def _normalize(x):
    if not torch.compiler.is_compiling():
        raise RuntimeError("--compile-rmsnorm=on but torch.compile did not run")
    return norm(x)


def install(model):
    compiled = torch.compile(_normalize, fullgraph=True, dynamic=False)
    model.compiled_norm = compiled
    for block in model.transformer.h:
        block.compiled_norm = compiled
