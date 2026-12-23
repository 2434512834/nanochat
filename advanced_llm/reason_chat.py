"""Generate a Chinese response from a Nanochat checkpoint, with no label access."""

import argparse
import json
import operator
import re

from nanochat.reasoning.protocol import parse_completion
from .reasoning import MODES, prompt
from .reason_eval import engine_draw, generate


_EQUATION = re.compile(r"([0-9]{1,12})([-+*/])([0-9]{1,12})=(-?[0-9]{1,24})")
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def arithmetic_consistency(text, mode):
    """Verify internal consistency only. Never infer a solution from user text."""
    if mode not in MODES:
        raise ValueError("Unknown mode")
    if mode == "direct":
        return "unverifiable"
    parsed = parse_completion(text, "steps")
    structured = mode == "structured_reasoning"
    if (not parsed.format_valid or parsed.step_count < 2 or bool(parsed.plan_content) != structured
            or bool(parsed.verification_content) != structured):
        return "malformed"
    previous = None
    for line in parsed.reasoning_content.splitlines():
        match = _EQUATION.fullmatch(line.strip())
        if not match:
            return "unverifiable"
        a, op, b, result = match.groups()
        left, right, value = int(a), int(b), int(result)
        if previous is not None and previous != left:
            return "inconsistent"
        if op == "/":
            if right == 0 or left != value * right:
                return "inconsistent"
        elif _OPS[op](left, right) != value:
            return "inconsistent"
        previous = value
    if parsed.content != str(previous):
        return "inconsistent"
    if structured:
        if op == "*" and right == 0:
            return "unverifiable"
        inverse = {"+": "-", "-": "+", "*": "/", "/": "*"}[op]
        if parsed.verification_content != f"{value}{inverse}{right}={left}":
            return "inconsistent"
    return "consistent"


def respond(draw, question, *, mode="direct", max_thinking_tokens=64, seed=42,
            verification=True, self_correction=False, enabled=True):
    """A bounded optional second pass sees the actual first completion, never a reference."""
    if (type(enabled) is not bool or type(verification) is not bool or mode not in MODES
            or (not enabled and (mode != "direct" or self_correction))):
        raise ValueError("Invalid reasoning policy")
    request = prompt({"question": question}, mode)
    attempts = generate(draw, request, max_thinking_tokens, seed, self_correction)
    last = attempts[-1]
    completion = last["text"] if last["stop"] == "eos" else None
    status = arithmetic_consistency(completion, mode) if completion and verification else None
    return dict(completion=completion, mode=mode, attempts=attempts, consistency=status,
                used=sum(a["used"] for a in attempts))


def main():
    import torch
    from nanochat.checkpoint_manager import build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--question", required=True)
    parser.add_argument("--mode", choices=MODES, default="direct")
    parser.add_argument("--max-thinking-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verification", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--self-correction", action="store_true")
    cfg = vars(parser.parse_args())
    model, tok, _ = build_model(cfg.pop("checkpoint_dir"), cfg.pop("step"), torch.device("cpu"),
                                "eval", attention_backend="sdpa")
    print(json.dumps(respond(engine_draw(model, tok), **cfg), ensure_ascii=False))


if __name__ == "__main__":
    main()
