"""Recurrent auxiliary predictions using the final FFN and tied output projection."""
import torch
import torch.nn.functional as F
from .chunked_loss import projected_loss


class PredictionLayer(torch.nn.Module):
    """Causal auxiliary decoder with a shared vocabulary and dedicated projections."""

    def __init__(self, config, make_ffn):
        super().__init__()
        from nanochat.attention_common import Linear
        width = config.n_embd
        self.heads = config.n_head
        self.input = Linear(2 * width, width, bias=False)
        self.qkv = Linear(width, 3 * width, bias=False)
        self.output = Linear(width, width, bias=False)
        self.ffn = make_ffn(config)

    def project(self, states, teacher, cos, sin):
        from nanochat.attention_common import apply_rotary_emb
        shape = (states.size(-1),)
        x = self.input(torch.cat((F.rms_norm(states, shape), F.rms_norm(teacher, shape)), -1))
        q, k, v = (part.unflatten(-1, (self.heads, -1)) for part in self.qkv(x).chunk(3, -1))
        rotary = q.size(-1) // 2
        q = apply_rotary_emb(q, cos[..., :rotary], sin[..., :rotary])
        k = apply_rotary_emb(k, cos[..., :rotary], sin[..., :rotary])
        return x, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def finish(self, x, attention):
        x = x + self.output(attention.transpose(1, 2).reshape_as(x))
        shape = (x.size(-1),)
        return F.rms_norm(x + self.ffn(F.rms_norm(x, shape)), shape)

    def forward(self, states, teacher, segments, cos, sin, *, query_positions=None):
        x, q, k, v = self.project(states, teacher, cos, sin)
        if query_positions is None:
            causal = (segments[:, :, None] == segments[:, None, :]).tril()
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal[:, None])
        else:
            # Reuse the trunk's bounded packed SDPA with an unlimited left
            # window. The query mask is rebuilt per block during backward.
            from nanochat.flash_attention import flash_attn_func
            out = flash_attn_func(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True,
                _document_mask=(query_positions, segments, -1),
            ).transpose(1, 2)
        return self.finish(x, out)


def resolve_depth(enabled, depth, *, explicit=False, resume=False):
    """Legacy positive depths enable MTP. Never silently change a resumed objective."""
    if enabled is True and not explicit and not resume:
        return 1
    if depth < 0 or (enabled is not None and enabled != (depth > 0)):
        raise ValueError("--mtp/--no-mtp conflicts with --mtp-depth or saved MTP objective")
    return depth


def freeze_auxiliary_decoder(model, optimizer):
    """Remove the dedicated MTP decoder from a primary-only update.

    setup_optimizer appends the decoder last in each matrix bucket. Trim the
    matching moment rows after importing Base state, before loading SFT state.
    """
    layer = getattr(model, "mtp_layer", None)
    if layer is None:
        return
    frozen = set(layer.parameters())
    active = []
    for group in optimizer.param_groups:
        params = group["params"]
        kept = [p for p in params if p not in frozen]
        if len(kept) == len(params):
            active.append(group)
            continue
        if group["kind"] == "adamw" and group.get("matrix"):
            # AdamW stores moments by parameter, with no stacked rows to trim.
            for param in params:
                if param in frozen:
                    optimizer.state.pop(param, None)
            if kept:
                group["params"] = kept
                active.append(group)
            continue
        if group["kind"] != "muon" or any(p in frozen for p in params[:len(kept)]):
            raise ValueError("Unexpected MTP parameter layout")
        if not kept:
            optimizer.state.pop(params[0], None)
            continue
        state = optimizer.state.get(params[0], {})
        if state:
            dist = torch.distributed
            world = dist.get_world_size() if dist.is_initialized() else 1
            chunk = (len(kept) + world - 1) // world
            for key in ("momentum_buffer", "second_momentum_buffer"):
                if key not in state:
                    continue
                if world > 1 and state[key].size(0) != chunk:
                    raise ValueError("Removing MTP changes the distributed Muon shard layout. "
                                     "Start SFT with --load-optimizer=0.")
                state[key] = state[key][:chunk].clone()
        group["params"] = kept
        active.append(group)
    optimizer.param_groups[:] = active
    layer.requires_grad_(False)


def future_labels(labels, depth, bos, *, transitions=None):
    # A shifted prediction must not use any ignored label or enter a new document.
    valid = labels.ne(-1) & labels.ne(bos)
    following = valid[:, 1:]
    if transitions is not None:
        following = following & ~transitions
    for offset in range(1, depth + 1):
        future = labels[:, offset:]
        valid = valid[:, :-1] & following[:, offset - 1:]
        yield future.masked_fill(~valid, -1)


def auxiliary_loss(model, states, labels, depth, bos, document_ids=None):
    # A, B, A are three distinct segments, just as in the packed trunk.
    # A valid prediction must not cross even one transition on its way to
    # the target, including when the final document reuses the starting ID.
    transitions = None if document_ids is None else document_ids[:, 1:] != document_ids[:, :-1]
    positions = None
    if model.mtp_layer is not None:
        if transitions is None:
            starts = labels.eq(bos)
        else:
            starts = torch.cat((torch.ones_like(transitions[:, :1]), transitions), dim=1)
        segments = starts.cumsum(1, dtype=torch.int32)
        if getattr(model, "mtp_block_attention", False):
            positions = torch.arange(labels.size(1) - 1, device=labels.device)
    teacher_ids = labels[:, :-1].clamp_min(0)
    total = 0
    for index, targets in enumerate(future_labels(labels, depth, bos, transitions=transitions)):
        teacher = model.transformer.wte(teacher_ids[:, index:]).to(states.dtype)
        if model.mtp_layer is not None:
            n = teacher.size(1)
            states = model.mtp_layer(states[:, :-1], teacher, segments[:, :n], model.cos[:, :n], model.sin[:, :n],
                                     query_positions=None if positions is None else positions[:n])
        else:
            hidden = F.rms_norm(states[:, :-1] + teacher, (states.size(-1),))
            states = F.rms_norm(hidden + model.transformer.h[-1].mlp(hidden), (states.size(-1),))
        size = model.loss_chunk_size or targets.numel()
        total = total + projected_loss(model._project_logits, states, targets, size, "sum",
                                       loss_fn=model._training_loss)
    return total / depth
