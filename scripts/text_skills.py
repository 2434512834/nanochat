"""Short native evaluation. Uses only prompts, public dependencies and model history."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from experiments.text_skills.agent.run_model import Greedy, ContextExhausted
from experiments.text_skills.agent.requirements_agent import Ticket, run
from nanochat.reasoning.planning import Plan
from nanochat.reasoning.scaling import Policy, decoder, search
from nanochat.training_routes.admission import parse_training_row, required_text

ROOT = Path(__file__).resolve().parents[1] / "experiments/text_skills"

# Separate from all three demonstrations. Only Env may see the acceptance fields.
TICKETS = {
    "missing": Ticket("拟定场馆入场规则", ("会员每次预约入场，按人数计。",
                      "人数限制尚待确认，超限时提示修改。"),
                      "会员", "预约入场", "人", 7, "提示修改", "缺失", "负责人确认每次最多 7 人。"),
    "conflict": Ticket("整理样品申领要求", ("研究员每次申领样品最多 9 份，超限时退回申请。",
                       "同级规范规定每次申领样品最多 6 份。"),
                       "研究员", "申领样品", "份", 6, "退回申请", "冲突", "负责人裁定每次最多 6 份。"),
    "amendment": Ticket("更新设备借用规定", ("旧规定允许员工每次借用设备最多 6 台，超限时拒绝整单。",
                        "已批准的更正将上限降至 3 台，其他条款不变。"),
                        "员工", "借用设备", "台", 3, "拒绝整单"),
}


def read_public(path, induction):
    raw = path.read_bytes()
    rows = {}
    for line in raw.decode("utf8").splitlines():
        item = parse_training_row(line)
        key = required_text(item.get("id"), "id")
        if key in rows or set(item) != {"id", "messages" if induction else "prompt"}:
            raise ValueError("Duplicate ID or unexpected public fields")
        if not induction:
            messages = [dict(role="user", content=required_text(item["prompt"], "prompt"))]
        else:
            messages = item["messages"]
            if not isinstance(messages, list) or len(messages) not in (1, 3):
                raise ValueError("Expected one question or a probe follow-up")
            for i, message in enumerate(messages):
                if (not isinstance(message, dict) or set(message) != {"role", "content"}
                        or message["role"] != ("assistant" if i == 1 else "user")):
                    raise ValueError("Invalid question history")
                required_text(message["content"], "content")
            if question_id(messages) != key:
                raise ValueError("Question digest mismatch")
        rows[key] = messages
    if not rows:
        raise ValueError("No questions")
    return rows, hashlib.sha256(raw).hexdigest()


def question_id(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()[:24]


def collect(rows, greedy):
    """The provided follow-up is available only if the model itself chose that probe."""
    outputs = {}
    for key, messages in sorted(rows.items(), key=lambda item: len(item[1])):
        if len(messages) > 1:
            parent = outputs.get(question_id(messages[:1]))
            if parent is None:
                raise ValueError("Missing probe question")
            if parent["stop"] != "assistant_end" or parent["answer"].strip() != messages[1]["content"]:
                outputs[key] = dict(id=key, answer="", stop="probe_failed", generated_tokens=0)
                continue
            messages = [messages[0], dict(role="assistant", content=parent["answer"]), messages[2]]
        try:
            text = greedy(messages)
        except ContextExhausted:
            outputs[key] = dict(id=key, answer="", stop="context", generated_tokens=0)
        else:
            outputs[key] = dict(id=key, answer=text, **greedy.turns[-1])
    return list(outputs.values())


def plans(draw, budget, retries):
    policy = Policy(budget=budget, candidates=1, refinements=retries, verification="off",
                    routing="fixed", refinement_source="latest")
    results = []
    for steps, edges in [
        (("发送通知", "起草", "审批"), ((1, 2), (2, 0))),
        (("归档", "核对金额", "核对日期", "登记"), ((1, 3), (2, 3), (3, 0))),
        (("写结论", "查资料", "提问题", "列证据"), ((2, 1), (1, 3), (3, 0))),
    ]:
        plan = Plan(steps, tuple((steps[a], steps[b]) for a, b in edges))
        row = search(plan.prompt(), draw, policy, check=plan.check)
        results.append(dict(prompt=plan.prompt(), first_ok=bool(row["first"] and plan.check(row["first"]) is None),
                            final_ok=row["answer"] is not None, **row))
    return results


def main():
    import torch
    from nanochat.checkpoint_manager import build_model
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--induction", type=Path, default=ROOT/"induction/sample/test_prompts.jsonl")
    p.add_argument("--writing", type=Path, default=ROOT/"writing/dev_prompts.jsonl")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--retries", type=int, choices=range(4), default=1)
    p.add_argument("--action-budget", type=int, choices=range(1, 33), default=9)
    p.add_argument("--only", action="append", choices=("planning", "writing", "induction", "agent"))
    args = p.parse_args()
    if args.output.exists() or args.source_step < 0 or args.max_new < 2:
        p.error("Use a new directory, nonnegative step and at least two tokens")
    tasks = args.only or ["planning", "writing", "induction", "agent"]
    model, tok, meta = build_model(args.source_dir, args.source_step, torch.device(args.device),
                                   "eval", attention_backend="sdpa")
    summary = dict(checkpoint=meta["checkpoint_id"], max_new=args.max_new, retries=args.retries,
                   action_budget=args.action_budget)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp)/"results"
        dest.mkdir()
        for task in dict.fromkeys(tasks):
            if task == "planning":
                outputs = plans(decoder(model, tok), args.max_new*(1+args.retries), args.retries)
                summary[task] = dict(first=sum(x["first_ok"] for x in outputs),
                                     final=sum(x["final_ok"] for x in outputs), total=len(outputs))
            elif task == "agent":
                outputs = []
                for name, ticket in TICKETS.items():
                    agent = Greedy(model, tok, args.max_new)
                    try:
                        result = run(ticket, agent, args.action_budget)
                        result.pop("messages")
                    except ContextExhausted:
                        result = dict(passed=False, reason="context")
                    outputs.append(dict(case=name, turns=agent.turns, **result))
                summary[task] = dict(accepted=sum(x["passed"] for x in outputs), total=len(outputs))
            else:
                rows, sha = read_public(getattr(args, task), task == "induction")
                outputs = collect(rows, Greedy(model, tok, args.max_new))
                summary[task] = dict(public_sha256=sha, finishes=Counter(x["stop"] for x in outputs))
            with (dest/(task+".jsonl")).open("x", encoding="utf8") as file:
                for row in outputs:
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=file)
        (dest/"report.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        dest.rename(args.output)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
