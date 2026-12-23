"""Tool-free inference from a completed local experiment with explicit SDPA policy."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.tokenizer import RustBPETokenizer
from .checkpoint import read, record, source_id
from .config import load, unique
from .evaluation import evaluate, generate
from .model import build


def restore(folder, device):
    recipe = load(folder / "config.json")
    result = json.loads((folder / "result.json").read_bytes(), object_pairs_hook=unique)
    if result.get("completed") is not True:
        raise ValueError("Only a completed experiment can be evaluated")
    state, stamp = read(folder / f"step-{recipe.training.steps:06}.json")
    identity = state["identity"]
    if (
        state["cursor"] != recipe.training.steps
        or stamp != result["checkpoint"]
        or identity["config"] != asdict(recipe)
        or identity["source_code"] != source_id(recipe)
    ):
        raise ValueError("Checkpoint, model configuration or source mismatch")
    blob = (folder / "tokenizer.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != identity["sources"]["tokenizer"]:
        raise ValueError("Tokenizer digest mismatch")
    tok = RustBPETokenizer.from_snapshot_bytes(blob, expected_vocab_size=recipe.model.vocab)
    net = build(recipe, device)
    net.load_state_dict(state["model"], strict=True)
    return net.eval(), tok, stamp


def policy(name, context):
    if name == "auto":
        return nullcontext()
    if name != "math" or context > 4096:
        raise ValueError("Use auto or the short-context math reference up to 4096 positions")
    return sdpa_kernel(SDPBackend.MATH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    parser.add_argument("--backend", required=True, choices=["math", "auto"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt")
    mode.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    net, tok, stamp = restore(args.folder, torch.device(args.device))
    with policy(args.backend, net.config.sequence_len):
        if args.prompt is not None:
            row = generate(net, tok, tok.render_next_turn(args.prompt))
            print(json.dumps(dict(row, checkpoint=stamp, backend=args.backend), ensure_ascii=False))
        else:
            rows = evaluate(net, tok)
            record(
                args.evaluate,
                dict(
                    checkpoint=stamp,
                    backend=args.backend,
                    device=args.device,
                    torch=str(torch.__version__),
                    generated_at=datetime.now(timezone.utc).isoformat(),
                    predictions=rows,
                ),
            )


if __name__ == "__main__":
    main()
