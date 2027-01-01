"""Greedy, tool-free evaluation. The reference is never part of a generation call."""

from pathlib import Path
import random

import torch

from eval.fixed_scoring import load_suite, score_case
from nanochat.corpus.fixed_batches import digest

DEV = Path(__file__).resolve().parents[1] / "eval/zh_capability_dev_v1.jsonl"
DEV_HASH = "a315a88fc978e84d0247b3a4b26bce51810af1ffa43e9317289549b4209246cb"


def chinese():
    return load_suite(DEV, expected_sha256=DEV_HASH)[0]


def needles(tok, length, seed):
    """Exact token budget. Same distractors for both members of each swapped pair."""
    rng = random.Random(seed)
    background = []
    counter = 0
    while len(background) < length:
        counter += 1
        background.extend(tok.encode(f"第{counter}处库房存放{rng.randrange(300)}本图册，周末闭馆。\n"))
    code1, code2 = rng.sample(range(1000, 10000), 2)
    for kind, fractions, question in (
        ("early", [0.03], "只写北站密码。"),
        ("middle", [0.50], "只写北站密码。"),
        ("late", [0.95], "只写北站密码。"),
        ("multi", [0.07, 0.88], "依次写北站和南站密码，用逗号隔开。"),
        ("join", [0.05, 0.91], "只写青鸟负责车站的密码。"),
    ):
        for swap, (a, b) in enumerate(((code1, code2), (code2, code1))):
            spans = [f"\n北站密码是{a}。\n", f"\n南站密码是{b}。\n"]
            if kind == "join":
                spans = ["\n青鸟负责北站。\n", f"\n南站密码是{b}，北站密码是{a}。\n"]
            suffix = tok.encode("\n" + question) + [tok.encode_special("<|assistant_start|>")]
            ids = [tok.get_bos_token_id(), tok.encode_special("<|user_start|>")]
            suffix.insert(-1, tok.encode_special("<|user_end|>"))
            head = len(ids)
            ids.extend(background[: length - head - len(suffix)])
            offsets = []
            for fraction, span in zip(fractions, spans):
                pos, value = int(fraction * len(ids)), tok.encode(span)
                if pos + len(value) > len(ids):
                    raise ValueError("Insufficient document space")
                ids[pos : pos + len(value)] = value
                offsets.append(pos)
            expected = f"{a},{b}" if kind == "multi" else str(a)
            yield f"{kind}-{swap}", ids + suffix, expected, offsets


@torch.inference_mode()
def prefill(model, tokens, chunk):
    cache = model.new_cache(tokens.size(0))
    for part in tokens[:, :-1].split(chunk, dim=1):
        if part.size(1):
            model(part, kv_cache=cache, logits_mode="none")
    return model(tokens[:, -1:], kv_cache=cache, logits_mode="last"), cache


@torch.inference_mode()
def cache_probe(model, tokens):
    ref = model(tokens, logits_mode="last")
    logits, cache = prefill(model, tokens, model.recipe.evaluation.chunk)
    if (
        cache.get_pos() != tokens.size(1)
        or not torch.isfinite(ref).all()
        or not torch.isfinite(logits).all()
    ):
        raise RuntimeError("Cache position or logits invalid")

    def size(x):
        if isinstance(x, torch.Tensor):
            return x.numel() * x.element_size()
        if isinstance(x, dict):
            x = x.values()
        return sum(size(y) for y in x)

    return dict(
        max_abs=float((ref - logits).abs().max()),
        top1_equal=bool(ref.argmax() == logits.argmax()),
        cursor=cache.get_pos(),
        kv_bytes=size([cache.k_cache, cache.v_cache]),
        state_bytes=size(cache.hybrid),
        smear_bytes=size(cache.prev_embedding),
    )


@torch.inference_mode()
def generate(model, tok, ids):
    v = model.recipe.evaluation
    tokens = torch.tensor([ids], device=model.get_device())
    meta = dict(input_tokens=len(ids), prompt_sha256=digest(tokens.cpu().numpy().tobytes()))
    if not ids or len(ids) + v.max_new_tokens > model.config.sequence_len:
        return dict(meta, error="context_budget", prediction="", output_tokens=0)
    scores, cache = prefill(model, tokens, v.chunk)
    end = tok.encode_special("<|assistant_end|>")
    out = []
    for i in range(v.max_new_tokens):
        if not torch.isfinite(scores).all():
            raise RuntimeError("Nonfinite decode logits")
        token = int(scores.argmax(-1).item())
        if token == end:
            break
        out.append(token)
        if i + 1 < v.max_new_tokens:
            scores = model(tokens.new_tensor([[token]]), kv_cache=cache, logits_mode="last")
    return dict(
        meta, prediction=tok.decode(out), output_tokens=len(out), stop="end" if token == end else "budget"
    )


def evaluate(model, tok):
    model.eval()
    v = model.recipe.evaluation
    rows = []
    for case in chinese():
        ids = tok.render_for_completion(
            {"messages": case["messages"] + [{"role": "assistant", "content": ""}]}
        )
        row = generate(model, tok, ids)
        result = score_case(case, row["prediction"])
        rows.append(
            dict(
                row,
                suite="zh",
                id=case["id"],
                expected=case["answer"],
                passed=result["normalized_correct"] and "error" not in row,
                **result,
            )
        )
    if v.long_tasks:
        for key, ids, expected, offsets in needles(
            tok, model.config.sequence_len - v.max_new_tokens, v.seed
        ):
            row = generate(model, tok, ids)
            rows.append(
                dict(
                    row,
                    suite="long",
                    id=key,
                    expected=expected,
                    offsets=offsets,
                    passed=row["prediction"].strip() == expected,
                )
            )
    if v.web:
        from .web_eval import prompts, score

        for case in prompts("test"):
            row = generate(model, tok, tok.render_next_turn(case["prompt"]))
            result = score(case["id"], row["prediction"])
            rows.append(
                dict(
                    row,
                    suite="web",
                    id=case["id"],
                    scoring=result,
                    passed=result["passed"] and "error" not in row,
                )
            )
    if v.reasoning:
        from .reasoning import MODES, cases, prompt, score

        for mode in MODES:
            for case in cases("test"):
                row = generate(model, tok, tok.render_next_turn(prompt(case, mode)))
                result = score(case, mode, row["prediction"])
                rows.append(
                    dict(
                        row,
                        suite=mode,
                        id=case["id"],
                        scoring=result,
                        passed=result["success"] and row.get("stop") == "end",
                    )
                )
    return rows
