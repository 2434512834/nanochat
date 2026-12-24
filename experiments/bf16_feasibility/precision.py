"""Construction and inspection of model storage policies."""

from collections import Counter

import torch
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.gpt import GPT, GPTConfig


def build_model(cfg, device, native):
    torch.manual_seed(cfg["seed"])
    apply_precision_policy(resolve_precision_policy(device, "bfloat16"))
    config = GPTConfig(sequence_len=cfg["context"], vocab_size=cfg["vocab"],
                       n_layer=cfg["layers"], n_head=cfg["heads"],
                       n_kv_head=cfg["heads"], n_embd=cfg["width"],
                       compute_dtype="bfloat16")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    if not native:
        # Cast parameters only. Rotary and other buffers retain upstream behavior.
        for parameter in model.parameters():
            parameter.data = parameter.detach().to(torch.bfloat16)
    model.configure_attention_backend(device, "sdpa")
    return model


def by_dtype(tensors):
    counts = Counter()
    nbytes = 0
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            counts[str(tensor.dtype)] += tensor.numel()
            nbytes += tensor.numel() * tensor.element_size()
    return dict(counts), nbytes


def storage(model, optimizer, pure):
    weights, weight_bytes = by_dtype(model.parameters())
    grads, gradient_bytes = by_dtype(p.grad for p in model.parameters())
    states, state_bytes = by_dtype(v for s in optimizer.state.values() for v in s.values())
    if pure:
        for counts in (weights, grads, states):
            assert set(counts) <= {"torch.bfloat16"}, counts
    return {"weights": weights, "gradients": grads, "optimizer_state": states,
            "weight_bytes": weight_bytes, "gradient_bytes": gradient_bytes,
            "optimizer_bytes": state_bytes}
