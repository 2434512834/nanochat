"""Compare greedy decoding and recursive MTP on an existing checkpoint."""
import argparse
import json
import statistics
import time

import torch

from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--source", default="base")
    parser.add_argument("--step", type=int)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--prompt", action="append", required=True)
    args = parser.parse_args()
    if args.tokens < 2 or args.repeats < 1:
        parser.error("Use at least two output tokens and one repeat")

    model, tokenizer, metadata = load_model(
        args.source, torch.device("cuda"), "eval", model_tag=args.model_tag, step=args.step,
        attention_backend="sdpa",
    )
    trained_depth = (metadata.get("user_config") or {}).get("mtp_depth")
    if type(trained_depth) is not int or args.depth > trained_depth:
        parser.error("Checkpoint does not record sufficient MTP training depth")
    engine = Engine(model, tokenizer)
    prompts = [tokenizer.encode(prompt, prepend=tokenizer.get_bos_token_id()) for prompt in args.prompt]
    modes = range(args.depth + 1)

    def run(prompt, depth):
        steps = engine.generate_steps(
            prompt, max_tokens=args.tokens, temperature=0, enable_tools=False,
            stop_on_terminal=False, speculative=depth > 0, mtp_draft_tokens=max(depth, 1),
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        first = next(steps)
        torch.cuda.synchronize()
        ttft = time.perf_counter() - start
        output = [first, *steps]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if len(output) != args.tokens:
            raise ValueError("Context policy did not allow the requested output budget")
        return output, (elapsed, ttft, (elapsed - ttft) / (args.tokens - 1),
                        torch.cuda.max_memory_allocated())

    expected = [run(prompt, 0)[0] for prompt in prompts]
    for depth in modes[1:]:
        for prompt, reference in zip(prompts, expected):
            if run(prompt, depth)[0] != reference:
                raise ValueError(f"MTP-{depth} disagrees with greedy decoding during warmup")

    timings = {depth: [] for depth in modes}
    for repeat in range(args.repeats):
        for prompt, reference in zip(prompts, expected):
            for depth in sorted(modes, key=lambda mode: (mode + repeat) % len(modes)):
                output, timing = run(prompt, depth)
                if output != reference:
                    raise ValueError(f"MTP-{depth} disagrees with greedy decoding")
                timings[depth].append(timing)
    report = {}
    for depth, rows in timings.items():
        elapsed, ttft, tpot, peak = zip(*rows)
        report["baseline" if depth == 0 else f"mtp_{depth}"] = {
            "tokens_per_second": args.tokens / statistics.median(elapsed),
            "ttft_p50_ms": 1000 * statistics.median(ttft),
            "tpot_p50_ms": 1000 * statistics.median(tpot),
            "peak_allocated_mib": max(peak) / 2**20,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
