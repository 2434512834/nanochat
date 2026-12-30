"""Verify frozen BASE completion through the KV cache and continuous batching."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import load_model_from_dir
from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.tokenizer import tokenizer_sha256


PROMPTS = ("中国的首都是", "深度学习是一种", "机器学习与人工智能的关系是")


def audit(root, tag, step):
    # Load versioned tensors for Prefix Cache invalidation. Both decoding entry
    # points enter inference mode internally after the model has been loaded.
    model, tokenizer, meta = load_model_from_dir(root, torch.device("cuda"), "eval",
                                                model_tag=tag, step=step, attention_backend="sdpa")
    engine = Engine(model, tokenizer, prefix_cache_bytes=32 << 20)
    queue = ContinuousBatch(engine, len(PROMPTS), prefill_chunk_size=4)
    bos = tokenizer.get_bos_token_id()
    plan = [(prompt, tokenizer.encode(prompt, prepend=bos), limit)
            for prompt, limit in zip(PROMPTS, (16, 32, 64), strict=True)]
    output = {}
    for _, tokens, limit in plan:
        output[queue.submit(tokens, limit, temperature=0)] = []
    while queue.pending or queue.active:
        for event in queue.tick():
            output[event.request_id].append((event.token_id, event.finish_reason))
        if queue.errors:
            raise ValueError(f"Continuous batching errors: {queue.errors}")
    results = []
    for (prompt, tokens, limit), observed in zip(plan, output.values(), strict=True):
        options = dict(max_tokens=limit, temperature=0, enable_tools=False)
        direct = [(row.token_ids[0], row.finish_reason[0]) for row in engine.generate_steps(tokens, **options)]
        for _ in range(2):
            cached = [(row.token_ids[0], row.finish_reason[0]) for row in engine.generate_steps(
                tokens, cache_scope="run5-local-acceptance", **options)]
            if cached != direct:
                raise ValueError("Prefix cache changed the completion")
        if direct != observed:
            raise ValueError(f"Continuous batching changed the greedy completion for {prompt!r}")
        ids = [token for token, reason in direct if reason not in ("bos", "eos")]
        results.append(dict(prompt=prompt, input_ids=tokens, max_new_tokens=limit, output_ids=ids,
                            output=tokenizer.decode(ids), finish_reason=direct[-1][1]))
    if not engine.prefix_cache.hits:
        raise ValueError("Prefix cache received no hits")
    return dict(checkpoint_id=meta["checkpoint_id"], checkpoint_step=meta["step"],
                tokenizer_sha256=tokenizer_sha256(tokenizer), prefix_hits=engine.prefix_cache.hits,
                attention_backend=model.attention_backend, requests=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.checkpoint_root, args.model_tag, args.step)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
