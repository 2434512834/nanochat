"""Replay a reference or run a checkpoint against a JSONL tool suite."""
import argparse
import json
from pathlib import Path

from .session import Session, validate_interactive


def run(row, respond):
    env = row["environment"]
    if not env.get("interactive") or "tools" not in env:
        raise ValueError("Expected an interactive tool environment")
    validate_interactive(row["verifier"],row.get("agent_steps", []),env)
    session = Session(env)
    messages = [dict(role="user",content=row["prompt"])]
    trace = []
    while not session.done:
        text = respond(list(messages),len(trace))
        if text is None:
            break
        observation = session.step(text)
        trace.append(dict(action=text, observation=observation))
        messages.extend([dict(role="assistant",content=text),dict(role="user",content=observation)])
    return dict(passed=session.passed, steps=len(trace), trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--source-dir", type=Path)
    parser.add_argument("--source-step", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reply-budget", type=int, default=256)
    args = parser.parse_args()
    if args.source_dir:
        import torch
        from nanochat.checkpoint_manager import build_model
        from scripts.kd_generate import InvalidAnswer, generate
        if args.source_step is None:
            parser.error("--source-step is required with --source-dir")
        model, tok, _ = build_model(args.source_dir,args.source_step,torch.device(args.device),"eval")

        def infer(messages, turn):
            try:
                return generate(model,tok,messages,args.reply_budget)
            except InvalidAnswer:
                return None

    total = passed = 0
    for line in args.suite.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if args.replay:
            actions = json.loads(row["answer"])
            def replay(messages, turn):
                return json.dumps(actions[turn],ensure_ascii=False) if turn < len(actions) else None
            result = run(row,replay)
            result["passed"] &= result["steps"] == len(actions)
        else:
            result = run(row,infer)
        total += 1
        passed += result["passed"]
        print(json.dumps(result,ensure_ascii=False))
    if not total:
        parser.error("Empty suite")
    print(json.dumps(dict(passed=passed,total=total)))
    if args.replay and total != passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
