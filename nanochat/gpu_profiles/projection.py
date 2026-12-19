import torch

from nanochat.attention_common import CausalSelfAttention


def _project(attention, x, cos_sin):
    if not torch.compiler.is_compiling():
        raise RuntimeError("--compile-projection=on but torch.compile did not run")
    return CausalSelfAttention.project(attention, x, cos_sin)


def install(model):
    compiled = torch.compile(_project, fullgraph=True, dynamic=False)
    for i, block in enumerate(model.transformer.h):
        if type(block.attn) is not CausalSelfAttention:
            raise ValueError(f"--compile-projection=on unsupported at layer {i}: "
                             f"{type(block.attn).__name__}")
        block.attn.compiled_projection = compiled
