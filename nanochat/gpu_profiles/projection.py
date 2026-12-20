import torch


def install(model):
    compiled = {}
    for block in model.transformer.h:
        cls = type(block.attn)
        method = getattr(cls, "project_inputs", None) or getattr(cls, "project", None)
        if method is None:
            raise ValueError(f"--compile-projection=on unsupported for {cls.__name__}")
        if method not in compiled:
            compiled[method] = torch.compile(method, fullgraph=True, dynamic=False)
        block.attn.compiled_projection = compiled[method]
