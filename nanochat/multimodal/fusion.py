"""Opt-in media prefixes for a native GPT. Text targets are already next-token shifted."""

from importlib import import_module

import torch
from torch import nn

from nanochat.context_policy import resolve_context_policy
from nanochat.engine import KVCache

MODALITIES = ("image", "vision", "audio", "video")


def modality(name):
    if name not in MODALITIES:
        raise ValueError(f"Unknown modality {name}")
    return import_module(f"nanochat.multimodal.{name}.data").SPEC


class Fusion(nn.Module):
    """Use the same prefix for supervised learning, full scoring and cached generation."""

    def __init__(self, decoder, encoders):
        super().__init__()
        if not encoders or set(encoders) - set(MODALITIES):
            raise ValueError("Expected a nonempty set of supported encoders")
        self.decoder = decoder
        self.encoders = nn.ModuleDict(encoders)
        self.projections = nn.ModuleDict(
            {
                name: nn.Linear(encoder.width, decoder.config.n_embd)
                for name, encoder in encoders.items()
            }
        )
        self.policy = getattr(
            decoder, "context_policy", None
        ) or resolve_context_policy(decoder.config)

    def _pack(self, tokens, media):
        if (
            tokens.ndim != 2
            or tokens.size(1) < 2
            or tokens.size(0) < 1
            or not media
            or set(media) - set(self.encoders)
        ):
            raise ValueError("Supply [batch, BOS + text] and configured media")
        blocks = []
        for name in MODALITIES:
            if name not in media:
                continue
            inputs = media[name]
            inputs = inputs if isinstance(inputs, tuple) else (inputs,)
            states = self.encoders[name](*inputs)
            if (
                states.ndim != 3
                or states.size(0) != tokens.size(0)
                or not states.size(1)
            ):
                raise ValueError("Each encoder must return [batch, time, width]")
            blocks.append(self.projections[name](states))
        features = torch.cat(blocks, dim=1).to(self.decoder.compute_dtype)
        if not features.isfinite().all():
            raise ValueError("Nonfinite projected media")
        slots = tokens.new_zeros(tokens.size(0), features.size(1))
        return torch.cat((tokens[:, :1], slots, tokens[:, 1:]), dim=1), features

    def forward(self, tokens, media, targets=None):
        packed, features = self._pack(tokens, media)
        self.policy.check_sequence_len(packed.size(1), model=self.decoder)
        if targets is not None:
            if (
                targets.shape != tokens.shape
                or targets.dtype != torch.long
                or (targets < -1).any()
                or (targets >= self.decoder.config.vocab_size).any()
                or not targets.ne(-1).any(dim=1).all()
            ):
                raise ValueError(
                    "Each row needs valid next-token labels, ignored positions use -1"
                )
            # The last media state predicts the original token following BOS.
            ignored = targets.new_full((targets.size(0), features.size(1)), -1)
            targets = torch.cat((ignored, targets), dim=1)
        return self.decoder(packed, targets=targets, media_embeddings=features)

    @torch.inference_mode()
    def generate(self, tokens, media, max_tokens, *, eos=None):
        if (
            self.training
            or type(max_tokens) is not int
            or max_tokens < 1
            or tokens.size(0) != 1
        ):
            raise ValueError(
                "Use eval mode, one request and a positive generation budget"
            )
        packed, features = self._pack(tokens, media)
        self.policy.check_request(packed.size(1), max_tokens, model=self.decoder)
        cfg = self.decoder.config
        cache = KVCache(
            1,
            cfg.n_kv_head,
            packed.size(1) + max_tokens - 1,
            cfg.attention_head_dim,
            cfg.n_layer,
            tokens.device,
            self.decoder.compute_dtype,
            kv_layers=self.decoder.kv_cache_layers(),
        )
        result = []
        for step in range(max_tokens):
            scores = self.decoder(
                packed,
                kv_cache=cache,
                logits_mode="last",
                media_embeddings=features if step == 0 else None,
            )
            if not scores.isfinite().all():
                raise ValueError("Nonfinite generation scores")
            packed = scores[:, -1].argmax(-1, keepdim=True)
            index = packed.item()
            if index == eos:
                break
            result.append(index)
        return result
