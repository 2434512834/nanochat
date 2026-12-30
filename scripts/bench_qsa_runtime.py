"""Measure QSA training, cached decoding and rollout on identical local GPU fixtures."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from nanochat.engine import Engine, KVCache
from nanochat.gpt import GPT, GPTConfig


class Terminals:
    """Reserve special IDs outside the random fixture vocabulary."""

    ids = {name: token for token, name in enumerate((
        "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>",
        "<|bos|>", "<|assistant_end|>",
    ), 506)}

    def get_bos_token_id(self):
        return 510

    def encode_special(self, name):
        return self.ids[name]


def make_model(backend, seed, length, paged=False):
    torch.manual_seed(seed)
    legacy = any(field.name == "qsa_paged_cache" for field in fields(GPTConfig))
    prior = {"qsa_paged_cache": paged} if legacy else {}
    config = GPTConfig(sequence_len=length + 64, vocab_size=512, n_layer=4, n_embd=128,
                       n_head=4, n_kv_head=2, qsa_budget=32, qsa_attention_backend=backend,
                       compute_dtype="bfloat16", **prior)
    model = GPT(config).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    torch.nn.init.normal_(model.transformer.h[-1].attn.c_proj.weight, std=.02)
    return model, legacy


def timed(function):
    torch.cuda.synchronize()
    start = perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1000


def training(model, tokens, warmup, steps):
    optimizer = model.setup_optimizer()
    rows = []
    for step in range(warmup + steps):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        start = perf_counter()
        events[0].record()
        loss = model(tokens[:, :-1], targets=tokens[:, 1:])
        events[1].record()
        loss.backward()
        events[2].record()
        optimizer.step()
        events[3].record()
        events[3].synchronize()
        wall = (perf_counter() - start) * 1000
        if step >= warmup:
            rows.append(dict(step_ms=wall, tokens_per_second=tokens[:, 1:].numel() * 1000 / wall,
                             forward_ms=events[0].elapsed_time(events[1]),
                             backward_ms=events[1].elapsed_time(events[2]),
                             optimizer_ms=events[2].elapsed_time(events[3]),
                             peak_bytes=torch.cuda.max_memory_allocated(), loss=loss.item(),
                             grad_norm=optimizer.last_step_stats["global_grad_norm"]))
    return {name: median(r[name] for r in rows) for name in rows[0]}


@torch.inference_mode()
def inference(model, legacy, ids, paged, steps):
    model.eval()
    c = model.config
    layout = model.kv_cache_options()
    if not legacy:
        layout["qsa_paged_cache"] = paged
    prompt, token = ids[:, :-1], ids[:, -1:]
    options = dict(max_tokens=16, temperature=0, enable_tools=False, stop_on_terminal=False)
    engine = Engine(model, Terminals(), **({} if legacy else {"qsa_paged_cache": paged}))
    prompt_ids = prompt[0].tolist()
    results = []
    for repeat in range(steps + 2):
        cache = KVCache(1, c.n_kv_head, c.sequence_len, c.attention_head_dim, c.n_layer,
                        model.get_device(), model.compute_dtype, **layout)
        _, prefill_ms = timed(lambda: model(prompt, kv_cache=cache, logits_mode="last"))
        torch.cuda.synchronize()
        prefill_bytes = sum(cache.qsa_memory_bytes().values())
        _, decode_ms = timed(lambda: [model(token, kv_cache=cache, logits_mode="last") for _ in range(16)])
        stream = engine.generate_steps(prompt_ids, **options)
        first, ttft_ms = timed(lambda: next(stream))
        rest, tail_ms = timed(lambda: list(stream))
        _, rollout_ms = timed(lambda: engine.generate_batch(prompt_ids, num_samples=2, **options))
        if repeat >= 2:
            results.append(dict(prefill_tokens_per_second=prompt.numel() * 1000 / prefill_ms,
                                decode_tokens_per_second=16000 / decode_ms, ttft_ms=ttft_ms,
                                tpot_ms=tail_ms / 15, prefill_cache_bytes=prefill_bytes,
                                rollout_ms=rollout_ms, rollout_tokens_per_second=32000 / rollout_ms))
    return ({key: median(r[key] for r in results) for key in results[0]},
            [first.token_ids[0], *(row.token_ids[0] for row in rest)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("compact", "triton"), default="compact")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.length < 128 or args.steps < 1 or args.rounds < 1:
        parser.error("Use contexts of 128 or more and positive sample counts")
    rng = torch.Generator(device="cuda").manual_seed(570)
    batch = torch.randint(500, (2, args.length + 1), generator=rng, device="cuda")
    runs = []
    with torch.compiler.set_stance("force_eager"):
        for index in range(args.rounds):
            seed = 42 + index
            train, _ = make_model(args.backend, seed, args.length)
            result = {"training": training(train, batch, 3, args.steps)}
            del train
            sequences = []
            for paged in (False, True):
                model, legacy = make_model(args.backend, seed, args.length, paged)
                report, sequence = inference(model, legacy, batch[:1], paged, args.steps)
                result["paged" if paged else "ordinary"] = report
                sequences.append(sequence)
                del model
            if sequences[0] != sequences[1]:
                raise ValueError("Paging changed greedy output in the benchmark fixture")
            runs.append(result)
    summary = {phase: {name: median(row[phase][name] for row in runs) for name in runs[0][phase]}
               for phase in runs[0]}
    args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                                           length=args.length, backend=args.backend, summary=summary, runs=runs),
                                       indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
