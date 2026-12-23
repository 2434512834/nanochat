"""Exercise native context extension and chunked GQA on a trained local Dense checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.engine import KVCache
from nanochat.training_routes.context_extension import apply_extension, extension_config


@torch.inference_mode()
def probe(directory, step, length, chunk):
    if step <= 0 or not 1 < chunk < length:
        raise ValueError("Need an updated model and at least two chunks")
    device = torch.device("cuda", 0)
    model, tok, meta = build_model(str(directory), step, device, "eval", attention_backend="sdpa")
    cfg = model.config
    if cfg.rope_mode != "native" or cfg.experts or cfg.text_profile == "qwen4":
        raise ValueError("Probe requires a native Dense baseline")
    if not all(b.attn.c_proj.weight.count_nonzero().item() for b in model.transformer.h):
        raise ValueError("Untrained attention output")
    # Synthetic positions are deliberately independent of evaluation answers and training samples.
    ids = []
    for i in range(length):
        ids.extend(tok.encode(f"第{i}段，图书馆的第{i % 37}排摆放着{(i * 7) % 113}本中文书。\n"))
        if len(ids) >= length:
            break
    tokens = torch.tensor(ids[:length], dtype=torch.long, device=device)[None, :]
    short = tokens[:, :cfg.sequence_len]
    ref_short = model(short, logits_mode="last")
    proposed = extension_config(cfg, length, "native")
    apply_extension(model, proposed)
    torch.testing.assert_close(model(short, logits_mode="last"), ref_short, rtol=0, atol=0)
    torch.cuda.reset_peak_memory_stats()
    ref = model(tokens, logits_mode="last")
    results = []
    for size in (chunk, chunk + 1):
        cache = KVCache(1, cfg.n_kv_head, length, cfg.attention_head_dim, cfg.n_layer, device, model.compute_dtype)
        for part in tokens[:, :-1].split(size, dim=1):
            model(part, kv_cache=cache, logits_mode="none")
        last = model(tokens[:, -1:], kv_cache=cache, logits_mode="last")
        if cache.get_pos() != length or not torch.isfinite(last).all() or not torch.isfinite(ref).all():
            raise ValueError("Cache offset mismatch or nonfinite output")
        delta = (last.float() - ref.float()).abs()
        results.append(dict(chunk=size, cursor=cache.get_pos(), max_abs=delta.max().item(),
                            mean_abs=delta.mean().item(), same_top1=bool(last.argmax() == ref.argmax())))
        del cache
    return dict(checkpoint_id=meta["checkpoint_id"], step=step, hardware=torch.cuda.get_device_name(),
                torch=torch.__version__, dtype=str(model.compute_dtype), length=length, mode=proposed.rope_mode,
                short_tokens=cfg.sequence_len, identical_short_last_logits=True, observations=results,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                input_sha256=hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=12288)
    parser.add_argument("--chunk", type=int, default=1024)
    args = parser.parse_args()
    record = probe(args.directory, args.step, args.length, args.chunk)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
