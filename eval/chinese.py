import hashlib
import json


def evaluate_daily_zh(split, predictions):
    from scripts.daily_zh import load, reward

    rows = load()[split]
    if not isinstance(predictions, dict) or set(predictions) != {r["text"] for r in rows}:
        raise ValueError("expected exactly one prediction per evaluation text")
    scores = [reward(r, predictions[r["text"]]) for r in rows]
    return dict(n=len(rows), exact=scores.count(1) / len(rows), mean_reward=sum(scores) / len(rows))


def evaluate_dialogue_zh(source, step, split, output, device):
    import torch

    from nanochat.checkpoint_manager import build_model
    from scripts.dialogue_zh import SOURCE, corpus, dump
    from scripts.kd_generate import InvalidAnswer, generate

    model, tok, meta = build_model(source, step, torch.device(device), "eval")
    results = []
    for r in corpus()[split]:
        try:
            reply = generate(model, tok, r["prompt"], 192)
        except InvalidAnswer:
            reply = None
        results.append(
            dict(
                **r,
                response=reply,
                exact=reply == r["chosen"],
                checkpoint=meta["checkpoint_id"],
                review="pending",
            )
        )
    dump(output, results)
    print(
        json.dumps(
            dict(
                split=split,
                n=len(results),
                exact=sum(r["exact"] for r in results),
                unfinished_or_invalid=sum(r["response"] is None for r in results),
                data_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            )
        )
    )
