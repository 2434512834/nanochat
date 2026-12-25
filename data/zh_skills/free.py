"""Greedy decoding directly from a nanochat checkpoint. No text executor."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model

from .prompt_io import prompts, put


@torch.inference_mode()
def responses(model, tok, requests, device, limit):
    groups = defaultdict(list)
    for row in requests:
        prefix = tok.render_for_completion(
            {"messages": row["messages"] + [{"role": "assistant", "content": ""}]}
        )
        groups[len(prefix)].append((row["task_id"], prefix))
    stop = tok.encode_special("<|assistant_end|>")
    for length, rows in sorted(groups.items()):
        if length >= model.config.sequence_len:
            raise ValueError("No context left for generation")
        for i in range(0, len(rows), 32):
            block = rows[i : i + 32]
            x = torch.tensor([ids for _, ids in block], device=device)
            done = torch.zeros(len(block), dtype=torch.bool, device=device)
            for _ in range(min(limit, model.config.sequence_len - length)):
                nxt = model(x, logits_mode="last")[:, -1].argmax(dim=-1)
                x = torch.cat([x, nxt[:, None]], 1)
                done |= nxt == stop
                if done.all():
                    break
            for (uid, _), ids in zip(block, x[:, length:].tolist(), strict=True):
                text = tok.decode(ids[: ids.index(stop)] if stop in ids else ids)
                yield {"mode": "pure_llm", "task_id": uid, "output": text, "finished": stop in ids}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["validation", "test"])
    p.add_argument("destination", type=Path)
    p.add_argument("--router", action="store_true")
    p.add_argument("--limit", type=int, default=96)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, meta = build_model(
        a.source, a.step, device, "eval", attention_backend="sdpa"
    )
    if a.limit <= 0:
        p.error("limit must be positive")
    print("Pure LLM", meta.get("checkpoint_id"), meta.get("effective_precision_policy"),
          "conversion", meta.get("precision_conversion"), "limit", a.limit)
    questions = prompts(a.root, a.split, a.router)
    put(a.destination, responses(model, tok, questions, device, a.limit))


if __name__ == "__main__":
    main()
