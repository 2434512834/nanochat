"""Generate offline sequence-KD targets with a local nanochat teacher."""
import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from scripts.post_train import field, read_rows


class InvalidAnswer(ValueError):
    """Generation failed the complete plain-text answer contract."""


@torch.no_grad()
def generate(model, tok, prompt, limit, *, temperature=0, seed=42):
    history = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    prefix = tok.render_for_completion({"messages": [*history, {"role": "assistant", "content": ""}]})
    stop = tok.encode_special("<|assistant_end|>")
    special = {tok.encode_special(name) for name in tok.get_special_tokens()}
    tokens = []
    budget = min(limit, model.config.sequence_len - len(prefix))
    if budget < 2:
        raise ValueError("Prompt leaves no room for teacher answer")
    for token in model.generate(prefix, budget, temperature=temperature, seed=seed):
        if token == stop:
            answer = tok.decode(tokens)
            if answer.strip() and "\ufffd" not in answer:
                return answer
            break
        if token in special:
            break
        tokens.append(token)
    raise InvalidAnswer("Invalid, empty or unfinished teacher answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, tok, meta = build_model(args.source, args.source_step, torch.device(args.device), "eval")
    lines = []
    for row in read_rows(args.prompts, {}):
        prompt = field(row, "prompt")
        answer = generate(model, tok, prompt, args.max_tokens)
        lines.append(json.dumps(dict(prompt=prompt, response=answer, teacher=meta["checkpoint_id"]),
                                ensure_ascii=False))
    with Path(args.output).open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
