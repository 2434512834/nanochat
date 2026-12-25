"""Single-request tool for the supported subset, with optional trained intent proposal."""

import argparse
import sys

from .exact import apply, parse


def predict(path, request):
    import torch

    from .intent import clauses, features, intent_model

    state = torch.load(path, map_location="cpu", weights_only=True)
    vocab, classes = state["vocab"], state["classes"]
    import contextlib

    with contextlib.redirect_stdout(sys.stderr):
        net = intent_model(vocab, "cpu")
        net.load_state_dict(state["weights"], strict=True)
        net.eval()
        parts, _ = clauses(request)
        if any(len(part) > 31 for part in parts):
            return None
        with torch.inference_mode():
            ix = torch.tensor([features(p, vocab) for p in parts])
            ids = net(ix)[:, -1, : len(classes)].argmax(dim=-1).tolist()
        return [classes[i] for i in ids]


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "request",
        nargs="?",
        help="Omit to read stdin verbatim, including the final newline.",
    )
    p.add_argument(
        "--model",
        help="Optional small intent checkpoint. Uncertain instructions are never guessed.",
    )
    a = p.parse_args()
    q = a.request if a.request is not None else sys.stdin.buffer.read().decode("utf8")
    try:
        verified, text = parse(q)
        plan = verified
        if a.model:
            proposal = predict(a.model, q)
            if proposal == verified:
                plan = proposal
            else:
                print("意图预测和明确指令不一致，已使用规则复核结果。", file=sys.stderr)
        result = apply(plan, text)
    except ValueError as exc:
        p.error(str(exc))
    sys.stdout.buffer.write(result.encode("utf8"))


if __name__ == "__main__":
    main()
