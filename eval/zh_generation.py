"""Native Engine generation for curriculum reports, including independent history policies."""
from functools import partial
import hashlib
import json
import re
from types import SimpleNamespace

from eval.fixed_scoring import collect_generation
from eval.zh_scoring import object_answer, score_turn, valid_format
from nanochat import chat_protocol
from nanochat.agent.session import Session, validate_interactive
from nanochat.reasoning.answer_verification import arithmetic_goal, verify_arithmetic_answer
from nanochat.reasoning.scaling import Policy, search
from nanochat.rewards import same, schema_validator


class TextOnlyModel:
    """Constrained mode masks protocol tokens except assistant EOS at every model step."""

    def __init__(self, model, tokenizer):
        import torch
        self.base = model
        ids = [tokenizer.encode_special(s) for s in tokenizer.get_special_tokens()
               if s != "<|assistant_end|>"]
        self.blocked = torch.tensor(ids, device=model.get_device(), dtype=torch.long)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def forward(self, *args, **kwargs):
        logits = self.base.forward(*args, **kwargs)
        if kwargs.get("logits_mode") != "last":
            raise ValueError("Use ordinary single-sample decoding for constrained mode")
        return logits.index_fill(-1, self.blocked, -float("inf"))


def _generate(engine, prompt, *, cap, seed, temperature=0., level=None):
    runner = engine
    if level is not None:
        runner = SimpleNamespace(generate_steps=partial(engine.generate_steps, control_level=level))
    r = collect_generation(runner, prompt, engine.tokenizer, max_tokens=cap,
                           enable_tools=False, temperature=temperature, seed=seed)
    # Retain original nonterminal IDs for history, but do not duplicate the token-level
    # provenance array in the report. The parser forbids any tool provenance here.
    r["prompt_tokens"] = len(prompt)
    r["prompt_sha256"] = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    return r


def _diagnostics(g):
    return {k: g[k] for k in ("completion", "finish_reason", "generated_tokens", "prompt_tokens",
                               "prompt_sha256", "repeated_3gram_ratio")}


def _prompt(engine, messages, history):
    if history is not None:
        return chat_protocol.render_next_turn(engine.tokenizer, messages[-1]["content"], history_tokens=history)
    return engine.tokenizer.render_for_completion(
        {"messages": [*messages, {"role": "assistant", "content": ""}]}, max_tokens=None)


def _trace_issue(user, value):
    """Check only a proposed derivation against numbered operations in the prompt."""
    initial = re.search(r"的初始值为(-?[0-9]+)。", user)
    operations = sorted(re.findall(r"第([1-9])步对当前值执行 ([+×÷-]) ([0-9]+)。", user))
    if not initial or not operations:
        return None
    steps = value["steps"]
    if len(operations) != len(steps):
        return "草稿的步骤数与题中指定的运算次数不一致。"
    previous = initial[1]
    for (index, op, operand), proposed in zip(operations, steps, strict=True):
        goal = arithmetic_goal(f"{previous} {op} {operand}")
        if goal and verify_arithmetic_answer(goal, proposed) != "passed":
            return f"草稿第{index}步未通过计算检查，请核对当前值和运算符。"
        previous = proposed
    if value["answer"].split(",")[-1] != steps[-1]:
        return "最终结果与最后一步不一致。"
    return None


def _public_check(user):
    """Derive format constraints from the displayed request only, never from the reference."""
    if "json" not in user.lower():
        return None
    kind = "json"
    if "answer" in user and "evidence" in user:
        if "steps" in user:
            kind = "reasoning"
        elif "confidence" in user:
            kind = "reliability"

    sources = dict(re.findall(r"^\[([A-Za-z])\] (.+)$", user, re.MULTILINE))

    def check(text):
        value = object_answer(text)
        if not valid_format(kind, value):
            return "输出的 JSON 对象无效，请逐项核对题目要求的字段、类型和取值范围。"
        if kind != "json" and sources:
            for i, label in enumerate(value["evidence"], 1):
                if label not in sources:
                    return f"第{i}条引用的编号未出现在题目中，请核对。"
            if "升序" in user and value["evidence"] != sorted(set(value["evidence"])):
                return "引用编号重复或未按要求排序。"
            if kind == "reliability" and value["answer"].isdigit():
                if not any(value["answer"] in re.findall(r"[0-9]+", sources[key])
                           for key in value["evidence"]):
                    return "给出的数字未在所引资料中出现，请核对依据。"
            if kind == "reasoning":
                return _trace_issue(user, value)
        return None
    return check


def _search(engine, messages, history, prefix, args, level, reserve):
    # The callback closes over visible context only. References and score functions
    # do not participate in selection or feedback.
    question = messages[-1]["content"]
    verified = args.mode == "verified"
    check = _public_check(question) if verified else None
    policy = Policy(candidates=args.candidates, refinements=args.refinements, routing="fixed",
                    budget=(args.candidates + args.refinements) * args.max_new_tokens,
                    verification="arithmetic" if verified and check is None else "off")
    attempts = []

    def draw(request, cap, seed, temperature):
        prompt = prefix if request == question else _prompt(
            engine, [*messages[:-1], {"role": "user", "content": request}], history)
        cap = min(cap, args.max_new_tokens)
        if len(prompt) + cap + reserve > engine.context_policy.runtime_max_len:
            return None, 0
        engine.context_policy.check_request(len(prompt), cap + reserve, model=engine.model)
        g = _generate(engine, prompt, cap=cap, seed=seed, temperature=temperature, level=level)
        attempts.append(g)
        text = g["completion"] if g["finish_reason"] == "eos" and not g["replacement_character_count"] else None
        return text, g["generated_tokens"]

    choice = search(question, draw, policy, seed=args.seed, check=check)
    first = attempts[0]  # The original request was checked before starting search.
    selected = next((g for g in attempts if g["finish_reason"] == "eos"
                     and g["completion"] == choice["answer"]), None)
    if selected is None:
        # Do not silently promote a truncated or rejected draft to the final answer.
        selected = dict(first, completion="", history_token_ids=[], finish_reason="rejected",
                        generated_tokens=0, repeated_3gram_ratio=0.)
    details = dict(search=dict(stop=choice["stop_reason"], attempts=[_diagnostics(g) for g in attempts],
                               trace=choice["trace"], selected=choice["answer"],
                               checked=any("issue" in s for s in choice["samples"]),
                               issues=[s.get("issue") for s in choice["samples"]]),
                   extra_calls=len(attempts)-1,
                   extra_generated_tokens=sum(g["generated_tokens"] for g in attempts[1:]),
                   extra_prefill_tokens=sum(g["prompt_tokens"] for g in attempts[1:]))
    return selected, first, details


def _item(row, turn, messages, answer, generation):
    fields = {k: row[k] for k in ("group_id", "skill", "task", "level", "scoring")}
    if row["task"] == "instruction" and row["skill"] == "rephrase":
        fields["paired_skill"] = row["paired_skill"]
    return dict(**fields, id=f"{row['id']}#{turn}", turn=turn, prompt_messages=messages,
                answer=answer, generalization=row.get("generalization", []), **_diagnostics(generation))


def evaluate_episode(row, engine, args):
    if row["scoring"] == "tool":
        if args.mode != "tool" or args.history != "self":
            raise ValueError("Interactive cases require self-history tool mode")
        return [_tool_episode(row, engine, args)]
    if args.mode == "tool":
        raise ValueError("Tool mode requires an interactive environment")
    history, transcript, items = None, [], []
    multi = len(row["messages"]) > 2
    for i in range(0, len(row["messages"]), 2):
        user, reference = row["messages"][i:i+2]
        messages = [*transcript, user]
        prompt = _prompt(engine, messages, history)
        reserve = chat_protocol.request_budget(args.max_new_tokens, multi_turn=multi)
        engine.context_policy.check_request(len(prompt), reserve, model=engine.model)
        level = None
        if args.control == "auto":
            from nanochat.control import control_level_for
            level = control_level_for({"messages": messages})
        extra = {}
        if args.mode in ("rerank", "verified"):
            g, first, extra = _search(engine, messages, history, prompt, args, level, int(multi))
            extra["first_correct"] = score_turn(row, reference["content"], first,
                                                sandbox=args.sandbox_code)["correct"]
        else:
            g = _generate(engine, prompt, cap=args.max_new_tokens, seed=args.seed, level=level)
        item = _item(row, i//2 + 1, messages, reference["content"], g)
        item.update(score_turn(row, item["answer"], g, sandbox=args.sandbox_code),
                    control_level=level, **extra)
        if multi:
            item["episode_id"] = row["id"]
            if args.history == "self":
                history = chat_protocol.append_assistant_turn(engine.tokenizer, prompt, g["history_token_ids"])
                transcript = [*messages, {"role": "assistant", "content": g["completion"]}]
            else:
                transcript = [*messages, reference]
        items.append(item)
    return items


# The incoming suite cannot add actions, supply a schema, or enable a runtime.
_ARGUMENT = {"list": None, "read": "path", "search": "query", "document": "id", "finish": "answer"}


def _action_schema(tool, arg):
    fields = {"tool": {"const": tool}}
    if arg is not None:
        fields[arg] = {"type": "string", "minLength": 1}
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def _validator(tools):
    return schema_validator(json.dumps({"oneOf": [
        _action_schema(tool, _ARGUMENT[tool]) for tool in [*tools, "finish"]]}))


def check_environment(env):
    if (not isinstance(env, dict) or env.get("interactive") is not True
            or env.keys() - {"tools", "documents", "files", "goal", "max_steps", "interactive"}
            or not isinstance(env.get("goal"), dict) or "answer" not in env["goal"]
            or env["goal"].keys() - {"answer", "required"}
            or not isinstance(env.get("tools"), list)
            or any(t not in ("list", "read", "search", "document") for t in env["tools"])
            or len(env["tools"]) != len(set(env["tools"]))):
        raise ValueError("Use only read-only local tool environments")
    validate_interactive("agent", [], env)


def validate_demonstration(row):
    """Replay the reference in an independent, bounded read-only workspace."""
    env = row.get("environment")
    check_environment(env)
    session = Session(env)
    validator = _validator(env["tools"])
    messages = row["messages"]
    for i in range(1, len(messages), 2):
        text = messages[i]["content"]
        if session.done or not validator.is_valid(object_answer(text)):
            raise ValueError("Invalid action in demonstration")
        observed = session.step(text)
        if i + 1 < len(messages) and messages[i+1]["content"] != observed:
            raise ValueError("Inconsistent observation in demonstration")
    if not session.passed:
        raise ValueError("Reference failed to complete the task")


def _tool_episode(row, engine, args):
    env = row["environment"]
    check_environment(env)
    validator = _validator(env["tools"])
    session = Session(env)
    transcript, history, user, actions, trace = [], None, row["messages"][0], [], []
    # A failed schema or permission check also consumes a call. No reference
    # action, goal, or recorded observation is used as the next model input.
    for _ in range(min(session.remaining, args.max_tool_calls)):
        messages = [*transcript, user]
        prompt = _prompt(engine, messages, history)
        engine.context_policy.check_request(len(prompt), args.max_new_tokens+1, model=engine.model)
        g = _generate(engine, prompt, cap=args.max_new_tokens, seed=args.seed)
        action = object_answer(g["completion"])
        allowed = g["finish_reason"] == "eos" and validator.is_valid(action)
        actions.append(action)
        step = dict(**_diagnostics(g), allowed=allowed)
        trace.append(step)
        if g["finish_reason"] != "eos":
            break
        if allowed:
            observation = session.step(g["completion"])
            if session.done:
                break
        else:
            observation = '{"ok":false,"error":"Invalid action or unavailable tool"}'
        step["observation"] = observation
        transcript = [*messages, {"role": "assistant", "content": g["completion"]}]
        history = chat_protocol.append_assistant_turn(engine.tokenizer, prompt, g["history_token_ids"])
        user = dict(role="user", content=observation)
    references = [object_answer(m["content"]) for m in row["messages"][1::2]]
    sequence_match = same(actions, references)
    item = _item(row, 1, messages, row["messages"][-1]["content"], g)
    item.update(tool_trace=trace, tool_calls=len(trace), tool_sequence_match=sequence_match,
                format_valid=all(t["allowed"] for t in trace), normal_end=g["finish_reason"] == "eos",
                exact_match=g["completion"] == item["answer"], correct=session.passed and sequence_match,
                tool_success=session.passed, generated_tokens=sum(t["generated_tokens"] for t in trace))
    return item
