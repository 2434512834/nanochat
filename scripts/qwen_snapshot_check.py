"""Run pack then verify in separate processes. Verification needs no source weights."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from nanochat.quantization.artifact import sha
from nanochat.quantization.qwen import convert_qwen
from nanochat.quantization.qwen_snapshot import load, publish


@torch.inference_mode()
def signature(model, tok):
    tokens = tok.encode("请只给出数字，七乘以九等于几？", add_special_tokens=False)
    y = model(torch.tensor([tokens], device=model.device), use_cache=False).logits
    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite logits")
    return dict(
        tokens=tokens,
        logits=hashlib.sha256(
            y.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest(),
        tied=model.model.embed_tokens.weight is model.lm_head.weight,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("proof", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--mode", choices=["w4", "fused", "native", "w8"], default="fused")
    args = p.parse_args()
    if args.source:
        from transformers import AutoTokenizer, AutoModelForCausalLM

        if args.proof.exists():
            raise FileExistsError(args.proof)
        hashes = {p.name: sha(p) for p in args.source.glob("*.safetensors")}
        tok = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
        m = (
            AutoModelForCausalLM.from_pretrained(
                args.source,
                local_files_only=True,
                use_safetensors=True,
                attn_implementation="sdpa",
                dtype=torch.bfloat16,
            )
            .eval()
            .cuda()
        )
        convert_qwen(m, args.mode)
        expected = signature(m, tok)
        digest = publish(args.snapshot, m, tok, args.mode, 32, hashes)
        with args.proof.open("x") as f:
            json.dump(
                dict(
                    expected=expected,
                    digest=digest,
                    bytes=sum(path.stat().st_size for path in args.snapshot.iterdir()),
                ),
                f,
            )
    else:
        record = json.loads(args.proof.read_bytes())
        m, tok = load(args.snapshot, record["digest"])
        loaded = torch.cuda.memory_allocated()
        if signature(m, tok) != record["expected"]:
            raise ValueError("Signature changed")
        print(
            json.dumps(
                dict(
                    verified=True,
                    loaded=loaded,
                    peak=torch.cuda.max_memory_allocated(),
                    bytes=record["bytes"],
                )
            )
        )


if __name__ == "__main__":
    main()
