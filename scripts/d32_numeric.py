"""Layer-wise D32 diagnostics. Timings here never count as throughput samples."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import _verify_manifest_files
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.tokenizer import get_tokenizer
from scripts.d32_preflight import resolve


def weights(root, step):
    meta = json.loads((root / f"meta_{step:06d}.json").read_bytes())
    _verify_manifest_files(root, step, meta)
    obj = torch.load(root / f"model_{step:06d}.pt", map_location="cpu", mmap=True, weights_only=False)
    if obj["checkpoint_id"] != meta["checkpoint_id"]:
        raise ValueError("Publication mismatch")
    return obj["model_state_dict"]


def updates(root):
    before, after = (weights(root, i) for i in (1, 2))
    if before.keys() != after.keys():
        raise ValueError("Changed state dict")
    norms, other = {}, {}
    for name, param in after.items():
        old = before[name]
        if old.shape != param.shape or old.dtype != param.dtype:
            raise ValueError(f"Changed tensor contract for {name}")
        if param.is_floating_point():
            bucket = norms if param.ndim == 2 else other
            bucket[name] = float((param - old).norm())
    print(json.dumps(dict(update_l2=norms, non_matrix_update_l2=other), allow_nan=False))


def probe(root, data, plan):
    tokenizer = get_tokenizer()
    model, _ = resolve(json.loads(plan.read_bytes()), tokenizer.get_vocab_size())
    model.to_empty(device="cuda")
    model.init_weights()
    model.load_state_dict(weights(root, 1), strict=True)
    model.configure_attention_backend("cuda", "sdpa")
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 1, 2048, "train", data_dir=[str(data)], device="cuda",
        independent_documents=True, fim_rate=.1)
    try:
        x, y, _, docs = next(loader)
        x, y, docs = (tensor.clone() for tensor in (x, y, docs))
    finally:
        loader.close()
    print(json.dumps(dict(input_sha256=hashlib.sha256(
        b"".join(t.cpu().numpy().tobytes() for t in (x, y, docs))).hexdigest(),
        valid=int(y.ne(-1).sum()))), flush=True)
    references = {}
    for mode in (None, "torch"):
        model.zero_grad(set_to_none=True)
        for block in model.transformer.h:
            block.attn.full_sequence_backend = mode
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        logits = model(x, document_ids=docs)
        losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none", ignore_index=-1)
        loss = losses.sum()/y.ne(-1).sum()
        loss.backward()
        torch.cuda.synchronize()
        row = dict(mode=mode or "standard", ce=loss.item(), cold_micro_seconds=time.monotonic()-start,
                   allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        grads = {key: p.grad for key, p in model.named_parameters() if p.requires_grad}
        if any(v is None for v in grads.values()):
            raise AssertionError("Missing gradients")
        norms = torch.stack(torch._foreach_norm(list(grads.values()), dtype=torch.float32))
        row["grad_norm"] = norms.norm().item()
        row["zero"] = [name for name, value in zip(grads, norms.tolist()) if value == 0]
        selected = {name: g for name, g in grads.items() if name.startswith(
            ("transformer.h.0.", "transformer.h.15.", "transformer.h.31."))}
        selected.update(logits=logits.detach(), loss=losses.detach())
        if mode is None:
            references = {k: t.cpu() for k, t in selected.items()}
        else:
            errors = {}
            for k, t in selected.items():
                ref = references[k].to(t.device)
                errors[k] = float((ref-t).float().norm()/ref.float().norm().clamp_min(1e-30))
            row["relative_l2"] = errors
        print(json.dumps(row, allow_nan=False), flush=True)
        del grads, selected, logits, losses, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--updates", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.updates:
        updates(args.root)
    else:
        probe(args.root, args.data, args.plan)
