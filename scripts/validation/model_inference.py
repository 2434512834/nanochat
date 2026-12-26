"""Full-prefix reference generation, cached generation and request isolation."""
from __future__ import annotations

from collections import defaultdict
from inspect import signature
from unittest.mock import patch

import torch

from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine, KVCache, sample_next_token
from .model import TOL, activate_paths, compare, rejects, require, tiny_model


class _Terminals:
    """Token IDs only. No tokenizer downloads, decoding helpers or tool calls."""
    def __init__(self, eos=126, bos=127):
        self.eos, self.bos = eos, bos

    def encode_special(self, symbol):
        return {"<|assistant_end|>": self.eos, "<|python_start|>": 122,
                "<|python_end|>": 123, "<|output_start|>": 124, "<|output_end|>": 125}[symbol]

    def get_bos_token_id(self):
        return self.bos


def _cache(model, tokens):
    cfg = model.config
    return KVCache(tokens.size(0), cfg.n_kv_head, tokens.size(1), cfg.attention_head_dim,
                   cfg.n_layer, tokens.device, model.compute_dtype, **model.kv_cache_options())


def logit_parity(actual, expected, tol):
    comparison = compare(actual, expected, tol, "cached logits")
    proposed, target = actual.argmax(-1), expected.argmax(-1)
    differences = (proposed != target).nonzero()
    return dict(**comparison, close_but_different=differences.size(0),
                examples=[dict(position=position, expected=target[tuple(position)].item(),
                               actual=proposed[tuple(position)].item())
                          for position in differences[:8].tolist()])


def _cached_logits(model, tokens, level, tol):
    full = model(tokens, control_level=level)
    cache = _cache(model, tokens)
    results = {}
    for path, width in (("prefill", tokens.size(1)), ("incremental", 1), ("chunked", 7)):
        cache.reset()
        require(cache.get_pos() == 0 and cache.prev_embedding is None and
                cache.control_level is None and not cache.hybrid, "stale cache after reset")
        cache.k_cache.fill_(torch.nan)
        cache.v_cache.fill_(torch.inf)
        chunks = []
        position = 0
        for chunk in tokens.split(width, 1):
            chunks.append(model(chunk, kv_cache=cache, control_level=level))
            position += chunk.size(1)
            require(cache.get_pos() == position, "incorrect KV cursor")
        results[path] = logit_parity(torch.cat(chunks, 1), full, tol)
        before = cache.k_cache.clone(), cache.v_cache.clone()
        rejects(lambda: model(tokens[:, :1], kv_cache=cache, control_level=level))
        require(cache.get_pos() == position and torch.equal(before[0], cache.k_cache)
                and torch.equal(before[1], cache.v_cache), "overflow mutated KV")
    if level is not None:
        cache.reset()
        model(tokens[:, :2], kv_cache=cache, control_level=level)
        rejects(lambda: model(tokens[:, 2:3], kv_cache=cache, control_level=(level + 1) % 4))
        require(cache.get_pos() == 2 and cache.control_level == level, "control changed within request")
    return results


def _continuous(engine):
    prompts = [[8, 9, 10, 11, 12], [21, 20, 19, 18, 17], [5, 6, 7], [19, 19, 18, 17, 10, 23]]
    queue = ContinuousBatch(engine, 3, prefill_chunk_size=2)
    requests = {queue.submit(prompt, 4): prompt for prompt in prompts}
    received = defaultdict(list)
    for _ in range(24):
        if not queue.pending and not queue.active:
            break
        for event in queue.tick():
            require(event.request_id in requests, "unowned batch result")
            received[event.request_id].append((event.token_id, event.finish_reason))
    require(not queue.pending and not queue.active, "batch failed to drain")
    mismatches = []
    for request_id, prompt in requests.items():
        steps = engine.generate_steps(prompt, max_tokens=4, temperature=0, pure_llm_mode=True)
        expected = [(step.token_ids[0], step.finish_reason[0]) for step in steps]
        if not expected or received[request_id] != expected:
            mismatches.append(dict(request=request_id, prompt=prompt, expected=expected,
                                   actual=received[request_id]))
    cancelled = queue.submit(prompts[0], 4)
    queue.tick()
    require(queue.cancel(cancelled) and not queue.active and not queue.pending, "cancel leaked a slot")
    return mismatches


def _trace(model, generate):
    logits = []
    forward = model.forward

    def observe(*args, **kwargs):
        result = forward(*args, **kwargs)
        if result is not None:
            logits.append(result[:, -1, :].clone())
        return result

    with patch.object(model, "forward", observe):
        result = generate()
    return result, torch.stack(logits, dim=1)


def _sample_paths(ctx, engine, prompt):
    rows = []
    model = engine.model
    for level, temperature, k, p in ((0, 0., None, 1.), (1, .65, 8, 1.), (2, .8, 16, .8), (3, 0., 1, 1.)):
        if p == 1:
            def direct():
                return list(model.generate(prompt, 4, temperature, k, ctx.seed, control_level=level))
        else:
            # GPT.generate has no top_p argument. Apply the production sampler to the full prefix.
            def direct():
                rng = torch.Generator(device=ctx.device).manual_seed(ctx.seed)
                ids = torch.tensor([prompt], device=ctx.device)
                for _ in range(4):
                    output = model(ids, control_level=level, logits_mode="last")[:, -1]
                    sample = sample_next_token(output, rng, temperature, k, top_p=p)
                    ids = torch.cat((ids, sample), dim=1)
                return ids[0, -4:].tolist()

        expected, ref = _trace(model, direct)
        for width in (None, 3):
            def cached():
                _, _, metadata = engine.generate_batch(
                    prompt, max_tokens=4, seed=ctx.seed, temperature=temperature, top_k=k, top_p=p,
                    prefill_chunk_size=width, pure_llm_mode=True, stop_on_terminal=False,
                    control_level=level, return_metadata=True)
                return metadata[0]

            metadata, actual = _trace(model, cached)
            proposed = metadata["generated_token_ids"]
            require(len(proposed) == 4 and metadata["finish_reason"] == "length", "fixed-step stop")
            # After divergence subsequent logits belong to different prefixes.
            end = next((i + 1 for i, (a, b) in enumerate(zip(expected, proposed, strict=True))
                        if a != b), 4)
            parity = logit_parity(actual[:, :end], ref[:, :end], TOL[ctx.dtype])
            rows.append(dict(level=level, temperature=temperature, top_k=k, top_p=p, chunk=width,
                             expected=expected, generated=proposed, logits=parity, compared=end,
                             close_but_different=proposed != expected, stop=metadata["finish_reason"]))
    return rows


def _boundaries(model, prompt):
    # Select a terminal equal to the actual greedy token without replacing the model or sampler.
    first = next(model.generate(prompt, 1, temperature=0))
    terminal = Engine(model, _Terminals(eos=first, bos=(first + 1) % 128))
    sequences, _, metadata = terminal.generate_batch(
        prompt, max_tokens=4, temperature=0, pure_llm_mode=True, return_metadata=True)
    require(sequences == [prompt] and metadata[0]["finish_reason"] == "eos"
            and metadata[0]["generated_token_ids"] == [first], "terminal inclusion or stop mismatch")
    limit = model.config.sequence_len
    exact = [5] * (limit - 1)
    require(len(list(terminal.generate_steps(exact, temperature=0, max_tokens=1))) == 1,
            "last legal generation token was rejected")
    rejects(lambda: list(terminal.generate_steps(exact, max_tokens=2)))
    rejects(lambda: list(model.generate(exact, 2)))
    rejects(lambda: list(terminal.generate_steps(exact + [6, 7], max_tokens=0)))
    rejects(lambda: list(terminal.generate_steps(prompt, max_tokens=1, control_level=4)))
    require(not list(terminal.generate_steps(prompt, max_tokens=0)), "generated despite zero budget")
    return dict(eos=first, limit=limit, excess="rejected", max_new_tokens=1)


def _repetition(engine):
    if "repetition_penalty" not in signature(engine.generate_steps).parameters:
        return dict(status="PENDING INTEGRATION", reason="Engine.generate_steps has no repetition_penalty")
    prompt = [7, 8, 7, 13, 15]
    for penalty in (1., 2.):
        expected = []
        for _ in range(4):
            ids = torch.tensor([prompt + expected], device=engine.model.get_device())
            logits = engine.model(ids)[0, -1].clone()
            used = ids.unique()
            old = logits[used]
            logits[used] = torch.where(old < 0, old * penalty, old / penalty)
            expected.append(logits.argmax().item())
        steps = engine.generate_steps(prompt, max_tokens=4, temperature=0, enable_tools=False,
                                      stop_on_terminal=False, repetition_penalty=penalty)
        require([step.token_ids[0] for step in steps] == expected, "repetition penalty mismatch")
    return dict(status="PASS")


@torch.inference_mode()
def run(ctx):
    model = tiny_model(ctx, conditional_embedding=True, n_kv_head=2, window_pattern="SL", short_window=8)
    model.eval()
    activate_paths(model)
    model.control_embedding.normal_(std=.25)
    ids = torch.randint(5, 120, (2, 64), device=ctx.device)
    require(not torch.equal(model(ids, control_level=0), model(ids, control_level=3)),
            "control level does not affect logits")
    parity = _cached_logits(model, ids, 2, TOL[ctx.dtype])
    prompt = ids[0, :13].tolist()
    engine = Engine(model, _Terminals())
    sampled = _sample_paths(ctx, engine, prompt)
    independent = _continuous(engine)
    boundaries = _boundaries(model, prompt)
    repetition = _repetition(engine)
    _, _, batch = engine.generate_batch(prompt, 2, temperature=0, max_tokens=4, control_level=0,
                                        pure_llm_mode=True, stop_on_terminal=False, return_metadata=True)
    expected = sampled[0]["expected"]
    batch_bad = [row for row in batch if row["generated_token_ids"] != expected or row["finish_reason"] != "length"]
    near = sum(row["close_but_different"] for row in parity.values())
    near += sum(row["close_but_different"] for row in sampled)
    errors = []
    if near:
        errors.append(f"Cached/full-prefix token disagreements: {near}")
    if independent:
        errors.append(f"Continuous batching mismatches: {len(independent)}")
    if batch_bad or len(batch) != 2:
        errors.append(f"Batch size {len(batch)}, mismatched rows: {len(batch_bad)}")
    failed = bool(errors)
    return dict(status="FAIL" if failed else "PASS", metrics=dict(close_but_different=near,
                generation_cases=len(sampled), continuous_mismatches=len(independent),
                batch_mismatches=len(batch_bad)), cached=parity, generation=sampled,
                continuous_failures=independent, batch=batch, boundaries=boundaries,
                repetition_penalty=repetition,
                reason="; ".join(errors) if failed else repetition.get("reason", ""),
                pending_integration=["repetition_penalty"] if repetition["status"] != "PASS" else [],
                scope="implemented Engine paths")
