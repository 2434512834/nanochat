"""Ask a local nanochat checkpoint a Chinese question in plain or simulated tool mode."""
import argparse
import json
from pathlib import Path

from nanochat.agent.evaluation import run_episode
from nanochat.agent.inference import (
    GenerationLimit, ModelResponder, add_model_options, fingerprint, model_options, offline, report_file,
)
from nanochat.agent.protocol import WRITE_TOOLS, available_tools, public_prompt
from nanochat.training_routes.admission import parse_training_row


def _demo():
    return dict(files={"库存.txt": "苹果存放在杭州仓库。"},
                inventory={"杭州仓库": {"苹果": 23, "香蕉": 9}, "上海仓库": {"香蕉": 15}},
                products={"苹果": "A01", "香蕉": "B02"},
                orders={"D10": {"product": "苹果", "status": "待发货"}},
                state={"草稿一": {"status": "draft", "fields": {"商品": "苹果"}}})


def environment(args):
    if args.mode == "chat":
        if args.tools or args.environment or args.allow_write or args.confirm:
            raise ValueError("Plain chat cannot take tools, environment or permissions")
        return None
    if args.mode == "readonly" and (args.allow_write or args.confirm):
        raise ValueError("Read-only mode cannot grant write permissions")
    if args.confirm and not args.allow_write:
        raise ValueError("Confirming simulated submissions requires --allow-write")
    if args.tools is None:
        tools = (["query_inventory", "query_order", "lookup_product", "calculate", "get_status"]
                 if args.mode == "business" else ["list", "read", "calculate", "query_inventory"])
        if args.allow_write:
            tools.extend(["create_draft", "update_draft", "submit", "cancel"])
    else:
        tools = args.tools
    if not tools:
        return None
    if set(tools) - available_tools() or len(set(tools)) != len(tools):
        raise ValueError("Select unique local v2 tools only")
    if set(tools) & WRITE_TOOLS and not args.allow_write:
        raise ValueError("Write-capable tools require --allow-write outside read-only mode")
    data = parse_training_row(args.environment.read_bytes()) if args.environment else _demo()
    if data.keys() - {"files", "documents", "tables", "inventory", "products", "orders", "calendar",
                      "knowledge", "state", "timeout_after_submit"}:
        raise ValueError("An inference fixture may provide only simulated data, no policy or goals")
    return dict(protocol_version=2, interactive=True, tools=tools, max_steps=args.max_steps,
                max_tool_calls=args.max_tool_calls, max_retries=args.max_retries, confirmed=args.confirm,
                permissions=["read", "write"] if args.allow_write else ["read"], **data)


def _plain(question, policy):
    try:
        answer = policy([dict(role="user", content=question)], 0)
    except GenerationLimit:
        answer = None
    g = policy.last
    return dict(answer=answer, failure=g["error"], trace=[dict(action=g["raw_text"], generation=g, event=None)],
                steps=1, elapsed_seconds=g["seconds"], generation_seconds=g["seconds"],
                generated_tokens=g["tokens"], prompt_tokens=g["prompt_tokens"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("question", help="Chinese task or chat message")
    parser.add_argument("--mode", choices=("chat", "auto", "readonly", "business"), default="auto")
    parser.add_argument("--tools", nargs="*", help="Explicit tool names; empty list switches to plain chat")
    parser.add_argument("--environment", type=Path, help="Local JSON file with simulated data only")
    parser.add_argument("--allow-write", action="store_true", help="Allow writes inside this simulation")
    parser.add_argument("--confirm", action="store_true", help="Confirm simulated submit/cancel for this session")
    parser.add_argument("--show-trace", action="store_true")
    parser.add_argument("--constrained", action="store_true", help="Apply JSON syntax constraints")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=7)
    parser.add_argument("--max-retries", type=int, default=1)
    add_model_options(parser)
    args = parser.parse_args(argv)
    if args.source_dir is None or args.source_step is None or not args.question.strip():
        parser.error("Provide a question, --source-dir and --source-step")
    offline()
    env = environment(args)
    if env is None and args.constrained:
        parser.error("JSON constraints require tool mode")
    options = model_options(args, args.constrained)
    with report_file(args.trace) as save:
        policy = ModelResponder.from_checkpoint(args.source_dir, args.source_step, **options)
        if env is not None:
            env["action_format"] = policy.action_format
        prompt = public_prompt(env, args.question) if env else args.question
        result = run_episode(prompt, env, policy) if env else _plain(prompt, policy)
        events = [step["event"] for step in result["trace"] if step["event"]]
        result.update(mode=args.mode if env else "chat", checkpoint_id=policy.checkpoint_id,
                      constrained=args.constrained, tools=env["tools"] if env else [],
                      tool_calls=sum(e["tool_name"] != "finish" for e in events),
                      errors=[e["error_type"] for e in events if e["error_type"]])
        if save:
            save(dict(prompt=prompt, environment_sha256=fingerprint(env), generation_config=options, **result))
    if not args.show_trace:
        del result["trace"]
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if result["failure"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
