"""Run base_train with Apple CCE on the native Softcap LM Head."""

import runpy

import torch

from nanochat.attention_common import Linear
from nanochat.gpt import GPT


def apple_training_loss(self, states, labels, reduction):
    from cut_cross_entropy import linear_cross_entropy

    if (not states.is_cuda or labels.dtype != torch.long
            or labels.device != states.device or self.config.text_profile == "qwen4"
            or type(self.lm_head) is not Linear or self.lm_head.bias is not None):
        raise RuntimeError("Apple CCE experiment requires a native CUDA Softcap LM Head")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError(f"Unsupported loss reduction: {reduction}")
    vocab = self.config.vocab_size
    torch._assert_async(((labels >= -1) & (labels < vocab)).all(), "invalid CE target")
    weight = self.lm_head.weight[:vocab].to(states.dtype)
    loss = linear_cross_entropy(states, weight, labels, softcap=15.0, ignore_index=-1,
                                filter_eps=None, reduction="sum" if reduction == "mean" else reduction)
    if reduction == "mean":
        loss = loss / labels.ne(-1).sum().clamp_min(1)
    return loss


if __name__ == "__main__":
    print("P1 experiment: Apple CCE, Softcap 15, gradient filtering disabled", flush=True)
    GPT._training_loss = apple_training_loss
    runpy.run_module("scripts.base_train", run_name="__main__", alter_sys=True)
