"""Audit shifted input and supervision counts. Compare padded and packed attention only."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.chat_protocol import render_complete_supervised_prefix
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_routes.policy import action_rows
from nanochat.training_routes.preference import _supervised_spans
from scripts.chat_sft_core import ConversationPacker

from .operators import benchmark, sample


def counts(slots, live, labels):
    if not 0 < labels <= live <= slots:
        raise ValueError("Bad supervision accounting")
    return dict(slots=slots, live=live, labels=labels, padding=slots-live, utilization=live/slots)


def audit(path, loss_masks=None, packed_batches=None):
    tok = RustBPETokenizer.from_directory(path / "tokenizer")
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tok, 2, 512, "train", device="cpu", data_dir=[str(path / "dataset")],
        shuffle_seed=2026, independent_documents=True)
    try:
        x, y, _, docs = next(loader)
        assert not y[:, :-1][docs[:, 1:] != docs[:, :-1]].ne(-1).any()
        base = counts(x.numel(), int((docs >= 0).sum()), int((y != -1).sum()))
    finally:
        loader.close()

    eos = tok.encode_special("<|assistant_end|>")

    def render(pair):
        conversation = {"messages": [{"role": "user", "content": pair[0]},
                                      {"role": "assistant", "content": pair[1]}]}
        return render_complete_supervised_prefix(tok, conversation, 513, eos)

    examples = [("请重复这段内容。" * (1+i % 4), "今天天气很好。" * length)
                for i in range(12) for length in (1, 2+i)]
    sft = ConversationPacker(examples, render, tok.get_bos_token_id(), 513, 2)
    batches = list(sft)
    if packed_batches is not None:
        packed_batches.extend(batches)
    assert sft.emitted == len(examples)
    total = sum(len(b.rows) * 512 for b in batches)
    live = sum(d >= 0 for b in batches for row in b.document_ids for d in row[:-1])
    labels = sum(sum(row[1:]) for b in batches for row in b.masks)
    assert labels == sum(sum(b.item_target_counts) for b in batches)
    rows = []
    for example in examples:
        ids, mask, *_ = render(example)
        assert mask[-1] and ids[-1] == eos
        rows.append((ids[:-1], [token if flag else -100 for token, flag in zip(ids[1:], mask[1:])]))
    active = sum(len(action_rows(r)[1]) for r in rows)
    spans = sum(part.stop-part.start for _, targets in rows for part in _supervised_spans(targets))
    assert labels == active == spans
    lengths = [len(x) for x, _ in rows]
    padded = sum(2 * max(lengths[i:i+2]) for i in range(0, len(rows), 2))
    if loss_masks is not None:
        pairs = []
        for i in range(0, len(rows), 2):
            width = max(lengths[i:i+2])
            for _, targets in rows[i:i+2]:
                pairs.extend([t != -100 for t in targets] + [False] * (width - len(targets)))
        loss_masks.update(base=y.ne(-1).flatten().tolist(),
                          sft=[bool(flag) for batch in batches for row in batch.masks for flag in row[1:]],
                          dpo=pairs, rlvr=[t != -100 for _, targets in rows for t in targets])
    return dict(base=base, sft=counts(total, live, labels),
                dpo=counts(padded, sum(lengths), spans), rlvr=counts(sum(lengths), sum(lengths), active),
                independent_lengths=lengths)


def masked_loss(mask):
    """Measure CE only. The model's LM head and any policy or reward terms are excluded."""
    torch.manual_seed(303)
    active = torch.tensor(mask, device="cuda", dtype=torch.bool)
    indices = active.nonzero().flatten()
    targets = torch.randint(13000, (len(mask),), device="cuda").masked_fill_(~active, -1)
    selected = targets.index_select(0, indices)
    logits = sample(len(mask), 13000)

    def ce(x, labels):
        capped = 15 * torch.tanh(x.float() / 15)
        return F.cross_entropy(capped, labels, ignore_index=-1, reduction="sum") / len(indices)

    def original(x):
        return ce(x, targets)

    def gather(x):
        return ce(x.index_select(0, indices), selected)

    loss = original(logits)
    grad, = torch.autograd.grad(loss, logits)
    assert not grad[~active].count_nonzero()
    opts = argparse.Namespace(warmup=20, steps=30, repeat=3)
    reference = (loss.detach(), grad)
    result = {name: benchmark(fn, (logits,), reference, torch.ones_like(loss), opts)
              for name, fn in (("ignore", original), ("gather", gather))}
    if max(result["gather"]["relative_l2"]) >= 1e-5:
        raise ArithmeticError("changed supervision or reduction")
    return result


def supervised_projection(batches):
    """Compare the existing dense and fixed-capacity heads on identical packed SFT rows."""
    from .train import build, parser

    def matrix(field):
        return torch.tensor([row for batch in batches for row in getattr(batch, field)], device="cuda")

    tokens, flags, docs = matrix("rows"), matrix("masks"), matrix("document_ids")
    x, docs = tokens[:, :-1], docs[:, :-1]
    targets = tokens[:, 1:].masked_fill(~flags[:, 1:].bool(), -1)
    count = int(targets.ne(-1).sum())
    capacity = ((count + 127) // 128) * 128
    if not 0 < count <= capacity < targets.numel():
        raise ValueError("Need a nonempty sparse SFT layout")
    args = parser().parse_args(["--batch", str(len(x)), "--out", "unused"])
    model, _ = build(args, "native", 2026)
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def score(limit):
        def loss(*_params):
            return model(x, targets, document_ids=docs, loss_reduction="sum",
                         sparse_lm_head_capacity=limit) / count
        return loss

    with torch.compiler.set_stance("force_eager"):
        loss = score(None)(*params)
        ref = (loss.detach(), *torch.autograd.grad(loss, params))
        results = {key: benchmark(score(limit), params, ref, torch.ones_like(loss), args)
                   for key, limit in (("dense", None), ("sparse", capacity))}
    return dict(slots=x.numel(), labels=count, capacity=capacity, loss=loss.item(),
                parameters=[n for n, p in model.named_parameters() if p.requires_grad], **results)


def attention(lengths):
    from flash_attn import flash_attn_varlen_func

    from nanochat.flash_attention import packed_document_attention_masks

    torch.manual_seed(101)
    sizes = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    offsets = F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
    width = max(lengths)
    positions = torch.arange(width, device="cuda")
    keep = positions[None] < sizes[:, None]
    # Precompute host-independent indices, as a collator would for a fixed layout.
    indices = keep.flatten().nonzero().flatten()
    inputs = tuple(sample(len(lengths), width, 4, 64) for _ in range(3))

    def padded(*xs):
        y = F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in xs), is_causal=True)
        return y.transpose(1, 2).flatten(0, 1).index_select(0, indices)

    def varlen(*xs):
        packed = [x.flatten(0, 1).index_select(0, indices) for x in xs]
        return flash_attn_varlen_func(*packed, offsets, offsets, width, width, causal=True)

    def packed_sdpa(*xs):
        n = sum(lengths)
        pos = torch.arange(n, device="cuda")
        starts = torch.zeros((1, n), device="cuda", dtype=torch.bool)
        starts[0, offsets[:-1].long()] = True
        mask = packed_document_attention_masks(pos, starts, [(-1, -1)])[(-1, -1)]
        if isinstance(mask, tuple):
            _, seg, _ = mask
            mask = ((seg[:, :, None] == seg[:, None, :]) & (pos <= pos[:, None]))[:, None]
        packed = [x.flatten(0, 1).index_select(0, indices).transpose(0, 1)[None] for x in xs]
        return F.scaled_dot_product_attention(*packed, attn_mask=mask)[0].transpose(0, 1)

    y = padded(*inputs)
    seed = torch.randn_like(y)
    ref = (y.detach(), *torch.autograd.grad(y, inputs, seed))
    opts = argparse.Namespace(warmup=20, steps=30, repeat=3)
    result = {}
    for key, fn in (("padded", padded), ("packed_sdpa", packed_sdpa), ("varlen", varlen)):
        with torch.no_grad():
            edited = tuple(x.clone() for x in inputs)
            for x in edited:
                x[0].zero_()
            assert torch.equal(fn(*inputs)[lengths[0]:], fn(*edited)[lengths[0]:])
        stats = benchmark(fn, inputs, ref, seed, opts)
        if max(stats["relative_l2"]) >= .02:
            raise ArithmeticError("packed attention disagrees with padded causal reference")
        result[key] = stats
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--measure-loss", action="store_true")
    p.add_argument("--measure-head", action="store_true")
    args = p.parse_args()
    masks = {} if args.measure_loss else None
    batches = [] if args.measure_head else None
    result = audit(args.directory, masks, batches)
    print(result)
    result["attention"] = attention(result["independent_lengths"])
    if masks:
        result["loss"] = {}
        for name, mask in masks.items():
            assert len(mask) == result[name]["slots"] and sum(mask) == result[name]["labels"]
            result["loss"][name] = masked_loss(mask)
    if batches:
        result["head"] = supervised_projection(batches)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
