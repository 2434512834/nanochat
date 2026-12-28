"""Paired tool-action SFT pilot on disjoint file names, using the real Agent session."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.agent.session import Session
from nanochat.checkpoint_manager import build_model, save_checkpoint
from scripts.kd_generate import InvalidAnswer, generate


def action(**fields):
    return json.dumps(fields, separators=(",", ":"))


def task(path, value):
    prompt = f"Read {path}. Return its digit."
    env = dict(interactive=True, tools=["read"], max_steps=2, files={path: str(value)},
               goal=dict(required=["read"], answer=value))
    return prompt, env


def example(tok, path, value):
    prompt, env = task(path, value)
    session = Session(env)
    read = action(tool="read", path=path)
    obs = session.step(read)
    finish = action(tool="finish", answer=value)
    session.step(finish)
    assert session.passed
    messages = [dict(role=role, content=text) for role, text in (
        ("user", prompt), ("assistant", read), ("user", obs), ("assistant", finish))]
    ids, mask = tok.render_conversation(dict(messages=messages))
    return ids[:-1], [token if supervise else -1 for token, supervise in zip(ids[1:], mask[1:])]


def evaluate(model, tok, paths):
    results = []
    model.eval()
    for index, path in enumerate(paths):
        prompt, env = task(path, (3 * index + 1) % 10)
        for attempt in range(5):
            session = Session(env)
            history = [dict(role="user", content=prompt)]
            first = False
            trace = []
            for turn in range(2):
                try:
                    text = generate(model, tok, history, 32, temperature=0 if attempt == 0 else 0.8,
                                    seed=10000 * index + 100 * attempt + turn)
                except InvalidAnswer as error:
                    trace.append(dict(error=str(error)))
                    break
                obs = session.step(text)
                trace.append(dict(action=text, observation=obs))
                if turn == 0:
                    first = "read" in session.used
                if session.done:
                    break
                history.extend([dict(role="assistant", content=text), dict(role="user", content=obs)])
            results.append(dict(path=path, attempt=attempt, first=first, reward=int(session.passed), trace=trace))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--fresh-holdout", action="store_true",
                        help="Exclude the pilot holdout from training and evaluate a new disjoint set")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(42)
    device = torch.device("cpu")
    model, tok, source = build_model(args.source, args.step, device, "eval")
    paths = [f"{letter}{i}" for letter in "abcdefgh" for i in range(8)]
    held = [f"{letter}{i}" for i, letter in enumerate("abcdefgh")]
    excluded = set(held)
    if args.fresh_holdout:
        held = [f"{letter}{(i + 3) % 8}" for i, letter in enumerate("abcdefgh")]
        excluded.update(held)
    samples = [example(tok, p, value) for p in paths if p not in excluded for value in range(10)]
    length = max(len(x) for x, _ in samples)
    assert length <= model.config.sequence_len
    xs = torch.tensor([x + [0] * (length-len(x)) for x, _ in samples])
    ys = torch.tensor([y + [-1] * (length-len(y)) for _, y in samples])
    report = dict(source=source["checkpoint_id"], seed=42, updates=args.updates,
                  train_examples=len(samples), held=held, max_training_length=length)
    report["before"] = evaluate(model, tok, held)
    model.train()
    optimizer = mixed_optimizer(model, lr=0.001, weight_decay=0.01)
    for step in range(1, args.updates + 1):
        batch = rng.sample(range(len(samples)), 12)
        optimizer.zero_grad(set_to_none=True)
        loss = model(xs[batch], targets=ys[batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            print(step, loss.item(), flush=True)
    checkpoint = args.output / "checkpoint"
    meta = dict(step=args.updates, model_config=asdict(model.config), phase="tool_action_sft",
                source_checkpoint_id=source["checkpoint_id"])
    save_checkpoint(checkpoint, args.updates, model.state_dict(), None, meta, tokenizer=tok)
    saved, tok, meta = build_model(checkpoint, args.updates, device, "eval")
    report["checkpoint_id"] = meta["checkpoint_id"]
    report["after"] = evaluate(saved, tok, held)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for phase in ("before", "after"):
        rows = report[phase]
        greedy = [r for r in rows if not r["attempt"]]
        sampled = [r for r in rows if r["attempt"]]
        mixed = sum(len({r["reward"] for r in sampled if r["path"] == p}) == 2 for p in held)
        print(phase, "greedy first/pass", sum(r["first"] for r in greedy), sum(r["reward"] for r in greedy),
              "sampled first/pass", sum(r["first"] for r in sampled), sum(r["reward"] for r in sampled),
              "mixed groups", mixed)


if __name__ == "__main__":
    main()
