"""Replay a reference or run a checkpoint against a JSONL tool suite."""
import argparse
import json
from pathlib import Path

from .session import Session, validate_interactive


def recent_history(messages, tokenizer, capacity):
    """Keep the original task and the newest complete action/observation pairs."""
    while len(messages) > 3:
        prompt = {"messages": [*messages, {"role": "assistant", "content": ""}]}
        if len(tokenizer.render_for_completion(prompt, max_tokens=None)) <= capacity:
            break
        messages = [messages[0], *messages[3:]]
    return messages


def run(row, respond, *, patch_path=None, expected_steps=None):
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
    if expected_steps is not None and len(trace) != expected_steps:
        session.passed = False
    if session.passed and patch_path is not None:
        from .snapshot import patch
        if not session.workspace.build or "overlay" not in session.workspace.build:
            raise ValueError("Patch export requires a Git snapshot")
        changes = patch(session.workspace)
        if not changes:
            raise ValueError("No source changes to export")
        with patch_path.open("xb") as stream:
            stream.write(changes)
    result = dict(passed=session.passed, steps=len(trace), trace=trace)
    from nanochat.rewards import structured
    formatted = 0
    failed_tool = False
    for turn in trace:
        try:
            action = structured(turn["action"])
            formatted += isinstance(action, dict) and isinstance(action.get("tool"), str)
        except (TypeError, ValueError, RecursionError):
            pass
        if turn["observation"].startswith("{"):
            obs = json.loads(turn["observation"])
            failed_tool |= obs.get("ok") is False or (
                isinstance(obs.get("result"), dict) and obs["result"].get("passed") is False)
    result.update(formatted_actions=formatted, encountered_failure=failed_tool,
                  recovered=failed_tool and session.passed)
    if "repository" in row:
        result.update(repository=row["repository"], changed_files=sorted(session.workspace.files),
                      public_passed=session.build_green)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--source-dir", type=Path)
    parser.add_argument("--source-step", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reply-budget", type=int, default=256)
    parser.add_argument("--patch-dir", type=Path)
    parser.add_argument("--report", type=Path, help="Write a compact evaluation record without task answers")
    args = parser.parse_args()
    if args.patch_dir:
        args.patch_dir.mkdir(parents=True, exist_ok=True)
    if args.source_dir:
        import torch
        from nanochat.checkpoint_manager import build_model
        from scripts.kd_generate import InvalidAnswer, generate
        if args.source_step is None:
            parser.error("--source-step is required with --source-dir")
        model, tok, meta = build_model(args.source_dir,args.source_step,torch.device(args.device),"eval")

        def infer(messages, turn):
            previous_tokens = counter["generated"]
            try:
                policy = getattr(model, "context_policy", None)
                context = policy.runtime_max_len if policy else model.config.sequence_len
                history = recent_history(messages, tok, context - args.reply_budget)
                return generate(model,tok,history,args.reply_budget,token_counter=counter)
            except InvalidAnswer as error:
                counter["generation_failure"] = str(error)
                counter["failed_generation_with_output"] = counter["generated"] > previous_tokens
                return None

    records = []
    total = passed = 0
    for line in args.suite.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        counter = {"generated": 0}
        target = args.patch_dir / f"{total:05d}.patch" if args.patch_dir else None
        if args.replay:
            actions = json.loads(row["answer"])
            def replay(messages, turn):
                return json.dumps(actions[turn],ensure_ascii=False) if turn < len(actions) else None
            result = run(row,replay,patch_path=target,expected_steps=len(actions))
        else:
            result = run(row,infer,patch_path=target)
            result["generated_tokens"] = counter["generated"]
            result["generation_failure"] = counter.get("generation_failure")
            result["failed_generation_with_output"] = counter.get("failed_generation_with_output", False)
        records.append({k: v for k, v in result.items() if k != "trace"})
        total += 1
        passed += result["passed"]
        print(json.dumps(result,ensure_ascii=False))
    if not total:
        parser.error("Empty suite")
    summary = dict(passed=passed, total=total, mode="replay" if args.replay else "model",
                   checkpoint_id=None if args.replay else meta["checkpoint_id"])
    steps = sum(r["steps"] + int(r.get("failed_generation_with_output", False))
                for r in records)
    failures = sum(r["encountered_failure"] for r in records)
    summary.update(formatted_action_rate=sum(r["formatted_actions"] for r in records) / steps if steps else None,
                   episodes_with_failure=failures,
                   recovery_rate=sum(r["recovered"] for r in records) / failures if failures else None,
                   generated_tokens_per_success=sum(r.get("generated_tokens", 0) for r in records) / passed
                   if passed and not args.replay else None)
    if args.report:
        with args.report.open("x", encoding="utf8") as stream:
            json.dump(dict(summary, tasks=records), stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    if args.replay and total != passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
