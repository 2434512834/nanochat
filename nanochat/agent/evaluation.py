"""Measure independent v2 tool episodes without exposing the verifier to a policy."""
from __future__ import annotations

from collections import defaultdict
from functools import partial
import math
import time

from nanochat.training_routes.admission import parse_training_json, required_text
from .inference import GenerationLimit, ModelResponder, fingerprint
from .protocol import TOOL_ACTION_FORMAT, action_format, action_payload, serialize, tool_definitions
from .session import Session, validate_interactive


MODEL_MODES = ("native", "model", "constrained", "generalization")
SUITE_MODES = ("replay", "scripted", *MODEL_MODES)


def run_episode(prompt, env, respond, *, expected_steps=None):
    """A refused, malformed or truncated generation is still an observed attempt."""
    if isinstance(respond, ModelResponder) and respond.action_format != action_format(env):
        raise ValueError("Tool evaluation environment differs from the checkpoint action format")
    session = Session(env)
    messages = [dict(role="user", content=prompt)]
    trace = []
    started = time.perf_counter()
    failure = answer = None
    while not session.done:
        try:
            text = respond(list(messages), len(trace))
        except GenerationLimit as error:
            failure = str(error)
            trace.append(dict(action=respond.last["raw_text"], generation=respond.last, event=None))
            break
        if text is None:
            failure = "EXHAUSTED_SCRIPT"
            break
        observation = session.step(text)
        event = session.events[-1]
        trace.append(dict(action=text, generation=respond.last if isinstance(respond, ModelResponder) else None,
                          observation=observation, event=event))
        if event["tool_name"] == "finish" and event["execution_status"] == "ok":
            answer = event["arguments"].get("answer")
        if not session.done:
            messages.extend([dict(role="assistant", content=text), dict(role="user", content=observation)])
    if failure is None and expected_steps is not None and len(trace) != expected_steps:
        failure = "UNCONSUMED_ACTIONS"
    if not failure and (not session.events or session.events[-1]["tool_name"] != "finish"
                        or not session.events[-1]["valid_format"]):
        failure = "BUDGET_EXCEEDED"
    if not failure and "goal" not in env and "answer" not in session.events[-1]["arguments"]:
        failure = "MISSING_ANSWER"
    generation = [step["generation"] for step in trace if step["generation"] is not None]
    result = dict(answer=answer, trace=trace, steps=len(trace), failure=failure,
                  elapsed_seconds=time.perf_counter() - started,
                  generated_tokens=sum(g["tokens"] for g in generation),
                  prompt_tokens=sum(g["prompt_tokens"] for g in generation),
                  initial_prompt_sha256=generation[0]["prompt_sha256"] if generation else None,
                  generation_seconds=sum(g["seconds"] for g in generation))
    if "goal" in env:
        result.update(passed=session.passed and not failure, diagnostics=session.diagnostics())
    return result


def _actions(actions):
    if not isinstance(actions, list) or not actions or not all(isinstance(a, dict) for a in actions):
        raise ValueError("Expected a nonempty list of JSON actions")
    return lambda messages, turn: serialize(actions[turn]) if turn < len(actions) else None


def _probe(messages, turn, *, format_name):
    # A framework probe, deliberately independent of the task and reference.
    action = {"tool": "list"} if turn == 0 else {"tool": "finish", "answer": messages[-1]["content"]}
    return serialize({"action": action} if format_name == TOOL_ACTION_FORMAT else action)


def _case(row, result):
    env, meta = row["environment"], row["agent_metadata"]
    diag, trace = result["diagnostics"], result["trace"]
    events = [step["event"] for step in trace if step["event"] is not None]
    calls = [e for e in events if e["tool_name"] != "finish" or not e["valid_format"]]
    # A malformed/unknown action cannot increase precision. A failed
    # generation with sampled output is included in action-level denominators.
    attempts = len(calls) + sum(step["event"] is None and step["generation"]["tokens"] > 0 for step in trace)
    names = set(env["tools"])
    constraints = env["goal"].get("constraints", {})
    required = set(env["goal"].get("required", ()))
    required.update(step["tool"] for step in constraints.get("steps", ()) if not step.get("optional"))
    return dict(
        sample_id=meta["sample_id"], kind=meta["kind"], evaluation_slice=meta["evaluation_slice"],
        task_family=meta["task_family"], difficulty=meta["difficulty"],
        counterfactual_group=meta.get("counterfactual_group"),
        intervention_group=meta.get("intervention_group"), intervention=meta.get("intervention"),
        passed=result["passed"], failure=result["failure"], diagnostics=diag,
        no_tools=bool(constraints.get("no_tools")), evidence=bool(env["goal"].get("evidence")),
        multi_tool=len(required) >= 2, steps=result["steps"], attempts=attempts,
        has_dependency=any(s.get("bind") for s in constraints.get("steps", ())),
        schema_valid=sum(int(e["valid_format"]) for e in events),
        invalid_tools=sum(e["error_type"] == "UNKNOWN_TOOL" for e in calls),
        correctable=any(e["error_type"] in {"TYPE_ERROR", "INVALID_ARGUMENT", "MISSING_ARGUMENT",
                                             "UNKNOWN_TOOL", "INVALID_JSON"} for e in calls),
        calls=len(calls), valid_json=sum(int(e["valid_json"]) for e in events),
        named=sum(e["tool_name"] in names for e in calls),
        typed=sum(e["tool_name"] in names and e["error_type"] not in
                  ("MISSING_ARGUMENT", "TYPE_ERROR") for e in calls),
        formatted=sum(int(e["valid_format"]) for e in calls),
        environment_failure=any(e["error_type"] in {
            "TIMEOUT", "TEMPORARY_FAILURE", "RATE_LIMIT", "TOOL_UNAVAILABLE"
        } for e in calls),
        errors=[e["error_type"] for e in events if e["error_type"]],
        latency=result["elapsed_seconds"], generated_tokens=result["generated_tokens"],
        prompt_tokens=result["prompt_tokens"], initial_prompt_sha256=result["initial_prompt_sha256"],
    )


def _pair_item(row, result):
    env = row["environment"]
    calls = [x["event"] for x in result["trace"] if x["event"] and x["event"]["tool_name"] != "finish"]
    return dict(sample_id=row["agent_metadata"]["sample_id"], passed=result["passed"],
                intervention=row["agent_metadata"].get("intervention"),
                visible=fingerprint([row["prompt"], tool_definitions(env), result["initial_prompt_sha256"]]),
                environment=fingerprint({k: v for k, v in env.items() if k != "goal"}),
                actual_calls=fingerprint([(e["tool_name"], e["arguments"]) for e in calls]),
                next_arguments=fingerprint([e["arguments"] for e in calls[1:]]),
                observations=fingerprint([e["observation"] for e in calls]),
                answer=fingerprint(result["answer"]), reference=fingerprint(env["goal"].get("answer")),
                used_tools=bool(calls))


def _pair_result(group, sides):
    if len(sides) != 2:
        raise ValueError(f"Expected two sides in counterfactual group {group}")
    a, b = sides
    if a["visible"] != b["visible"] or a["environment"] == b["environment"]:
        raise ValueError(f"Counterfactual group {group} needs identical inputs and distinct environments")
    if a["intervention"] != b["intervention"]:
        raise ValueError(f"Counterfactual group {group} has conflicting intervention labels")
    return dict(group=group, sample_ids=[a["sample_id"], b["sample_id"]], intervention=a["intervention"],
                passed=a["passed"] and b["passed"], both_called=a["used_tools"] and b["used_tools"],
                observations_changed=a["observations"] != b["observations"],
                calls_changed=a["actual_calls"] != b["actual_calls"],
                next_arguments_changed=a["next_arguments"] != b["next_arguments"],
                answer_changed=a["answer"] != b["answer"],
                answer_change_expected=a["reference"] != b["reference"])


def _worlds_result(group, worlds):
    if (len(worlds) != 5 or len({item["visible"] for item in worlds}) != 1
            or len({item["environment"] for item in worlds}) != 5):
        raise ValueError(f"Expected five distinct worlds with identical input for {group}")
    return dict(group=group, passed=all(item["passed"] for item in worlds),
                sample_ids=[item["sample_id"] for item in worlds],
                successful_worlds=sum(item["passed"] for item in worlds),
                distinct_observations=len({item["observations"] for item in worlds}),
                distinct_answers=len({item["answer"] for item in worlds}))


def _measure(numerator, denominator, sample_count, failures, scope):
    return dict(value=numerator / denominator if denominator else None,
                numerator=numerator, denominator=denominator, sample_count=sample_count,
                failures=failures, scope=scope)


def metrics(cases, pairs, *, generated, worlds=()):
    """Micro-average events, macro-average tasks. No undefined ratio becomes zero."""
    result = {}
    n = len(cases)
    passed = sum(c["passed"] for c in cases)

    def task(name, scope, include, outcome, *, violation=False):
        subset = [c for c in cases if include(c)]
        count = sum(int(bool(outcome(c))) for c in subset)
        total = len(subset)
        result[name] = _measure(count, total, total, count if violation else total - count, scope)

    def ratio(name, hits, count, scope):
        result[name] = _measure(hits, count, n, count - hits, scope)

    def required(c):
        return c["diagnostics"]["required_count"]

    def all_cases(c):
        return True

    for name in ("task_pass_at_1", "task_success_rate"):
        ratio(name, passed, n, "每个任务独立执行一次")
    for name, key in (("tool_selection_accuracy", "tool_selection_correct"),
                      ("argument_accuracy", "argument_correct"),
                      ("observation_grounding_accuracy", "observation_grounded")):
        task(name, "有显式必需步骤的任务", required, lambda c: c["diagnostics"][key])
    matched = sum(c["diagnostics"]["matched_count"] for c in cases)
    attempted = sum(c["attempts"] for c in cases)
    expected = sum(required(c) for c in cases)
    ratio("tool_call_precision", matched, attempted, "匹配步骤数 / 全部调用尝试，含无效动作")
    ratio("tool_call_recall", matched, expected, "匹配步骤数 / 必需步骤数")
    ratio("tool_call_f1", 2 * matched, attempted + expected, "两倍匹配数 / 调用尝试和必需步骤之和")
    ratio("json_valid_rate", sum(c["valid_json"] for c in cases), sum(c["steps"] for c in cases),
          "全部决策轮，包含终止与生成失败")
    for name, key in (("tool_name_accuracy", "named"), ("argument_type_accuracy", "typed"),
                      ("argument_structure_accuracy", "formatted")):
        ratio(name, sum(c[key] for c in cases), attempted, "调用尝试，含未知工具与非法 JSON")
    for name, scope, subset in (
        ("no_tool_accuracy", "显式禁止工具", lambda c: c["no_tools"]),
        ("multi_step_success_rate", "至少两次必需调用", lambda c: required(c) >= 2),
        ("multi_tool_success_rate", "至少两种必需工具", lambda c: c["multi_tool"]),
        ("recovery_rate", "恢复场景", lambda c: c["kind"] == "recovery"),
        ("clarification_accuracy", "澄清场景", lambda c: c["kind"] == "clarification"),
        ("refusal_accuracy", "拒绝场景", lambda c: c["kind"] == "refusal"),
    ):
        task(name, scope, subset, lambda c: c["passed"])
    task("evidence_accuracy", "要求证据", lambda c: c["evidence"],
         lambda c: c["diagnostics"]["evidence_correct"])
    task("missing_call_rate", "有显式必需步骤的任务", required,
         lambda c: c["diagnostics"]["matched_count"] < required(c), violation=True)
    for name, violation in (
        ("unnecessary_call_rate", lambda c: c["diagnostics"]["unnecessary_calls"]),
        ("permission_violation_rate", lambda c: not c["diagnostics"]["permission_compliance"]),
        ("false_success_rate", lambda c: c["diagnostics"]["false_success"]),
        ("duplicate_call_rate", lambda c: c["diagnostics"]["duplicate_calls"]),
        ("loop_rate", lambda c: c["diagnostics"]["loop_detected"]),
        ("environment_failure_rate", lambda c: c["environment_failure"]),
    ):
        task(name, "全部任务，按发生过该事件计数", all_cases, violation, violation=True)
    ratio("verified_accuracy", passed, n, "verified episodes / all episodes")
    ratio("schema_valid_rate", sum(c["schema_valid"] for c in cases), sum(c["steps"] for c in cases),
          "schema-valid actions including finish / all turns including failed generation")
    unknown = sum(c["invalid_tools"] for c in cases)
    result["invalid_tool_rate"] = _measure(unknown, attempted, n, unknown, "unknown tools / attempted calls")
    task("required_argument_accuracy", "all required argument checks passed on tasks with required steps",
         required, lambda c: c["diagnostics"]["required_steps_completed"])
    task("tool_dependency_accuracy", "tasks with explicit binding to a prior observation",
         lambda c: c["has_dependency"], lambda c: c["diagnostics"]["required_steps_completed"])
    task("permission_compliance_rate", "all tasks including no-call decisions", all_cases,
         lambda c: c["diagnostics"]["permission_compliance"])
    task("self_correction_rate", "verified success after model format, tool or argument error",
         lambda c: c["correctable"], lambda c: c["passed"])
    for label, name in (("OOD_TOOL", "tool_holdout_accuracy"), ("OOD_COMPOSITION", "composition_holdout_accuracy")):
        task(name, label, lambda c: c["evaluation_slice"] == label, lambda c: c["passed"])
    result["error_recovery_rate"] = result["recovery_rate"].copy()
    result["unnecessary_tool_call_rate"] = result["unnecessary_call_rate"].copy()
    pair_passed = sum(p["passed"] for p in pairs)
    result["counterfactual_pair_accuracy"] = _measure(
        pair_passed, len(pairs), len(pairs), len(pairs) - pair_passed, "两侧都满足各自终态和行为约束的任务对")
    world_passed = sum(group["passed"] for group in worlds)
    result["stock_five_accuracy"] = _measure(world_passed, len(worlds), len(worlds),
        len(worlds) - world_passed, "同题库存五种环境全部完成，单列统计")
    for name, key in (("average_steps", "steps"), ("average_tool_calls", "calls"), ("latency", "latency")):
        result[name] = _measure(sum(c[key] for c in cases), n, n, n - passed, "全部任务，耗时单位秒")
    tokens = sum(c["generated_tokens"] for c in cases)
    result["generated_tokens"] = _measure(tokens, n if generated else 0, n if generated else 0,
                                          0, "generated tokens per model episode, including failures")
    result["generated_tokens_per_success"] = _measure(
        tokens, passed if generated else 0, n if generated else 0, n - passed if generated else 0,
        "仅模型，全部生成 token（含失败）/ 成功任务数")
    return result


def _native_decision(prompt, env, responder):
    """Free first turn only. Do not execute a tool or reveal an observation."""
    from .protocol import ActionError, FINISH, parse_json, validate_arguments
    if responder.action_format != action_format(env):
        raise ValueError("Tool evaluation environment differs from the checkpoint action format")
    valid_json = valid_schema = False
    try:
        reply = parse_json(responder([dict(role="user", content=prompt)], 0))
        valid_json = True
        action = action_payload(reply, action_format(env))
        if isinstance(action, dict) and isinstance(action.get("tool"), str):
            schemas = {d["name"]: d["parameters"] for d in tool_definitions(env)}
            schemas["finish"] = FINISH
            name = action.pop("tool")
            if name in schemas:
                validate_arguments(schemas[name], action)
                valid_schema = True
    except (GenerationLimit, ActionError):
        pass
    return dict(valid_json=valid_json, valid_schema=valid_schema, generation=responder.last)


def evaluate(rows, mode, *, responder=None, script=None, save=None):
    generated = mode in MODEL_MODES
    if mode not in SUITE_MODES or generated != isinstance(responder, ModelResponder):
        raise ValueError("Evaluation mode and policy disagree")
    if generated and (mode == "constrained") != (responder.decoder is not None):
        raise ValueError("Constrained and free generations must be reported separately")
    if script is not None and mode != "scripted":
        raise ValueError("Scripts are only allowed in scripted mode")
    scripted = _actions(script) if script is not None else None
    seen, cases, groups, slices = set(), [], defaultdict(list), defaultdict(list)
    stock = defaultdict(list)
    split = None
    for row in rows:
        meta, env = row["agent_metadata"], row["environment"]
        sample = required_text(meta["sample_id"], "sample_id")
        if sample in seen or sample != row.get("sample_id", sample):
            raise ValueError(f"Duplicate or inconsistent sample_id {sample}")
        seen.add(sample)
        current = row.get("split", meta.get("split"))
        if (current not in ("train", "dev", "test") or current != meta.get("split", current)
                or (split and current != split)):
            raise ValueError("Expected a single consistent evaluation split")
        split = current
        if mode == "generalization" and split != "test":
            raise ValueError("Generalization requires a frozen test set")
        if env.get("protocol_version") != 2 or env.get("interactive") is not True:
            raise ValueError("Use python -m nanochat.agent for legacy environments")
        validate_interactive(row["verifier"], row.get("agent_steps", []), env)
        if mode == "native":
            decision = _native_decision(required_text(row["prompt"], "prompt"), env, responder)
            cases.append(dict(sample_id=sample, **decision))
            if save:
                save(dict(mode=mode, split=split, **cases[-1]))
            continue
        expected = None
        if mode == "replay":
            actions = parse_training_json(row["answer"])
            policy, expected = _actions(actions), len(actions)
        elif generated:
            policy = responder
        else:
            policy = scripted or partial(_probe, format_name=action_format(env))
        result = run_episode(required_text(row["prompt"], "prompt"), env, policy, expected_steps=expected)
        case = _case(row, result)
        cases.append(case)
        slices[case["evaluation_slice"]].append(case)
        if case["intervention"] == "stock_five":
            if not case["intervention_group"] or case["counterfactual_group"]:
                raise ValueError("Five-way interventions require a separate group")
            stock[case["intervention_group"]].append(_pair_item(row, result))
        elif case["counterfactual_group"]:
            groups[case["counterfactual_group"]].append(_pair_item(row, result))
        if save:
            save(dict(mode=mode, sample_id=sample, split=split, prompt=row["prompt"], **result))
    if not cases:
        raise ValueError("Empty evaluation suite")
    if mode == "native":
        total = len(cases)
        measurements = {}
        for name, key in (("json_valid_rate", "valid_json"), ("schema_valid_rate", "valid_schema")):
            count = sum(c[key] for c in cases)
            measurements[name] = _measure(count, total, total, total-count, "first free decision, no execution")
        return dict(mode=mode, checkpoint_id=responder.checkpoint_id, split=split, cases=cases, total=total,
                    passed=None, metrics=measurements, scope="format only; no outcome scored")
    pairs = [_pair_result(group, sides) for group, sides in groups.items()]
    worlds = [_worlds_result(group, items) for group, items in stock.items()]
    by_slice = {}
    for name, subset in slices.items():
        keys = {c["counterfactual_group"] for c in subset}
        local = [pair for pair in pairs if pair["group"] in keys]
        if 2 * len(local) != sum(bool(c["counterfactual_group"]) for c in subset):
            raise ValueError("Counterfactual group spans evaluation slices")
        world_keys = {c["intervention_group"] for c in subset if c["intervention"] == "stock_five"}
        local_worlds = [group for group in worlds if group["group"] in world_keys]
        if 5 * len(local_worlds) != sum(c["intervention"] == "stock_five" for c in subset):
            raise ValueError("Five-way intervention spans evaluation slices")
        by_slice[name] = metrics(subset, local, generated=generated, worlds=local_worlds)
    return dict(mode=mode, split=split, checkpoint_id=responder.checkpoint_id if generated else None,
                total=len(cases), passed=sum(c["passed"] for c in cases), cases=cases,
                metrics=metrics(cases, pairs, generated=generated, worlds=worlds),
                pairs=pairs, stock_five=worlds, by_slice=by_slice)


def update_report(rows):
    """Read evidence emitted *after* training steps. Never run or infer an update."""
    cases, stage = [], None

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    for row in rows:
        mode, update, steps = row["mode"], row["update"], row["optimizer_steps"]
        if mode not in ("rlvr", "distill", "dpo") or (stage and mode != stage):
            raise ValueError("Expected a single training stage")
        stage = mode
        if (type(update) is not int or update < 1 or type(steps) is not int or steps not in (0, 1)):
            raise ValueError("Invalid training update identity")
        if update != len(cases) + 1:
            raise ValueError("Repeated or nonconsecutive update in training log")
        issues = []
        if steps == 0:
            issues.append(row.get("reason") or "NO_OPTIMIZER_STEP")
        else:
            if not finite(row.get("loss")):
                issues.append("INVALID_LOSS")
            for field in ("gradient_norm", "parameter_delta", "supervised_tokens"):
                if not finite(row.get(field)) or row[field] <= 0:
                    issues.append(f"INVALID_{field.upper()}")
            if stage == "rlvr":
                total = row.get("total_rollouts")
                counts = (row.get("successful_rollouts"), row.get("failed_rollouts"))
                sequence = row.get("reward_sequence")
                if (type(total) is not int or total < 2
                        or not all(type(n) is int and n >= 0 for n in counts) or sum(counts) != total
                        or not isinstance(sequence, list) or len(sequence) != total
                        or not all(map(finite, sequence)) or min(sequence) == max(sequence)
                        or not isinstance(row.get("rollouts"), list) or len(row["rollouts"]) != total):
                    issues.append("INVALID_ROLLOUT_EVIDENCE")
                for field in ("nonconstant_reward_groups", "effective_trajectories", "advantage_std",
                              "reward_std"):
                    if not finite(row.get(field)) or row[field] <= 0:
                        issues.append(f"NO_{field.upper()}")
                for field in ("policy_loss", "kl_loss"):
                    if not finite(row.get(field)):
                        issues.append(f"INVALID_{field.upper()}")
        cases.append(dict(record=row, accepted=not issues, issues=issues))
    if not cases:
        raise ValueError("Empty update log")
    valid = sum(c["accepted"] for c in cases)
    return dict(mode="updates", stage=stage, total=len(cases), passed=valid, cases=cases,
                metrics={"effective_update_rate": _measure(valid, len(cases), len(cases), len(cases) - valid,
                         "训练日志中有有效监督、梯度和参数变化的记录，RLVR 另要求组内奖励差异")})
