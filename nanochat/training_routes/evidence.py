"""Opt-in eager training helper. Span annotations never enter the GPT inputs."""
from contextlib import ExitStack
from dataclasses import dataclass
from threading import get_ident
import math
import torch
from nanochat.attention_common import CausalSelfAttention


@dataclass(frozen=True)
class Link:
    """All coordinates are zero-based in the packed input. End is exclusive."""
    layer: int
    head: int
    row: int
    query: int
    start: int
    end: int


def evidence_loss(model, ids, targets, links, *, weight, document_ids=None, reset_positions=False):
    """Return total, token-mean CE and the mean over supervised layers for one eager training batch.

    Average links within each layer, then give each supervised layer equal weight.
    One gold span per (layer, head, example, query). Use only past evidence.
    Read the actual post-RoPE, normalized Q/K in this forward only. No persistent
    hooks or additional projections. Links are training metadata, never tokens.
    """
    if not model.training or not torch.is_grad_enabled() or model.recompute_mode != "off":
        raise ValueError("eager training with gradients and recomputation off required")
    c = model.config
    if (c.text_profile != "native" or c.experts or c.attention_dropout or c.vision_image_size
            or c.mx_qat or c.attention_variant or c.dsa_top_k or c.use_mla
            or any(not isinstance(b.attn, CausalSelfAttention) for b in model.transformer.h)):
        raise ValueError("requires native dense causal GQA/MHA without dropout or MX")
    if (ids.ndim != 2 or ids.shape != targets.shape or ids.device != targets.device
            or ids.dtype not in (torch.int32, torch.int64) or targets.dtype != torch.long
            or not bool(targets.ne(-1).any()) or bool(((targets < -1) | (targets >= c.vocab_size)).any())):
        raise ValueError("supply next-token labels in GPT format (-1 means ignore)")
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    B,T = ids.shape
    if T > c.sequence_len or bool(((ids < 0) | (ids >= c.vocab_size)).any()):
        raise ValueError("Input exceeds the configured context or vocabulary")
    if document_ids is not None:
        if document_ids.shape != ids.shape or document_ids.device != ids.device:
            raise ValueError("document_ids mismatch")
        # A document ID repeated later in a row must not reopen a prior segment.
        starts = torch.ones_like(document_ids, dtype=torch.bool)
        starts[:,1:] = document_ids[:,1:] != document_ids[:,:-1]
        segments = starts.long().cumsum(1)
    else:
        segments = None
    groups, seen = {}, set()
    for e in links:
        if not isinstance(e,Link) or any(type(i) is not int for i in vars(e).values()):
            raise ValueError("expected integer Link coordinates")
        if not (0 <= e.layer < c.n_layer and 0 <= e.head < c.n_head and
                0 <= e.row < B and 0 <= e.start < e.end <= e.query < T):
            raise ValueError("out of bounds or non-past evidence")
        index = e.layer, e.head, e.row, e.query
        if index in seen:
            raise ValueError("duplicate link for one attention row")
        seen.add(index)
        left, _ = model.window_sizes[e.layer]
        if left >= 0 and e.query - e.start > left:
            raise ValueError("source lies outside this query's context")
        groups.setdefault(e.layer, []).append(e)
    if not seen and weight:
        raise ValueError("positive auxiliary weight needs evidence annotations")
    collected = []
    positions = torch.arange(T, device=ids.device)
    def capture(layer, annotations):
        rows, heads, queries, starts, ends = torch.tensor(
            [(e.row, e.head, e.query, e.start, e.end) for e in annotations],
            device=ids.device, dtype=torch.long).unbind(1)
        if segments is not None and not torch.equal(segments[rows, queries], segments[rows, starts]):
            raise ValueError("source lies outside this query's document")
        left = model.window_sizes[layer][0]
        def observe(q, k):
            # Never build an all-query by all-key matrix just for the auxiliary loss.
            key_heads = heads // (c.n_head // c.n_kv_head)
            vec = q[rows,queries,heads].float()
            keys = k[rows,:,key_heads,:].float()
            with torch.autocast(device_type=ids.device.type, enabled=False):
                scores = torch.einsum("nd,ntd->nt",vec,keys) / math.sqrt(vec.shape[-1])
            valid = positions <= queries[:,None]
            if segments is not None:
                valid = valid & (segments[rows] == segments[rows,queries,None])
            if left >= 0:
                valid = valid & (positions >= queries[:,None] - left)
            gold = valid & (positions >= starts[:,None]) & (positions < ends[:,None])
            # Minus log mass of the span, not a demand for uniform attention over it.
            all_log = torch.logsumexp(scores.masked_fill(~valid,-torch.inf),-1)
            gold_log = torch.logsumexp(scores.masked_fill(~gold,-torch.inf),-1)
            collected.append(all_log-gold_log)
        return observe
    # Only this eager call needs to see post-RoPE Q/K. Leave the GPT and
    # Block signatures, projection implementation and existing hooks alone.
    owner = get_ident()
    with ExitStack() as hooks:
        for layer, annotations in groups.items():
            observe = capture(layer, annotations)
            def attach(module, args, kwargs, *, observer=observe):
                if get_ident() == owner:
                    if "_observe_qk" in kwargs:
                        raise RuntimeError("conflicting Q/K observers")
                    return args, dict(kwargs, _observe_qk=observer)
            attn = model.transformer.h[layer].attn
            hooks.enter_context(attn.register_forward_pre_hook(attach, with_kwargs=True))
        main = model(ids, targets, loss_reduction="mean", document_ids=document_ids,
                     reset_document_positions=reset_positions)
    if len(collected) != len(groups):
        raise RuntimeError("the selected layers were not called exactly once")
    aux = torch.stack([values.mean() for values in collected]).mean() if collected else main.new_zeros(())
    return main + weight * aux, main, aux
