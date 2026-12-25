"""Verify explicit task constraints against actual v2 execution events, never a reference trace."""
from __future__ import annotations

from collections import Counter

from nanochat.rewards import same

from .protocol import ERRORS, WRITE_TOOLS
from .tools import check_files, path


def _names(names, tools):
    return isinstance(names, list) and all(isinstance(x, str) and x in tools for x in names)


def validate_goal(env: dict) -> None:
    goal, tools = env.get("goal"), set(env["tools"])
    if (not isinstance(goal, dict)
            or goal.keys() - {"answer", "files", "absent", "required", "evidence", "state", "constraints"}
            or not ("answer" in goal or goal.get("files") or goal.get("absent") or goal.get("state"))
            or not _names(goal.get("required", []), tools)
            or not isinstance(goal.get("state", {}), dict)):
        raise ValueError("Missing or invalid v2 verification goal")
    check_files(goal.get("files", {}))
    if not isinstance(goal.get("absent", []), list):
        raise ValueError("Invalid absent file list")
    for name in goal.get("absent", []):
        path(name)
    evidence = goal.get("evidence", [])
    if not isinstance(evidence, list) or any(
            not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str)
            or type(item[1]) is not int or item[1] < 0 for item in evidence):
        raise ValueError("Expected [document, line] evidence")
    if len({tuple(item) for item in evidence}) != len(evidence):
        raise ValueError("Duplicate evidence")
    rules = goal.get("constraints", {})
    if (not isinstance(rules, dict)
            or rules.keys() - {"no_tools", "forbidden", "steps", "allow_extra"}
            or not _names(rules.get("forbidden", []), tools)
            or type(rules.get("no_tools", False)) is not bool
            or type(rules.get("allow_extra", True)) is not bool
            or not isinstance(rules.get("steps", []), list)):
        raise ValueError("Invalid v2 behavior constraints")
    if rules.get("no_tools") and (rules.get("steps") or goal.get("required")):
        raise ValueError("No-tool task may not require tool calls")
    for index, step in enumerate(rules.get("steps", [])):
        if (not isinstance(step, dict)
                or step.keys() - {"tool", "arguments", "error", "bind", "exact", "optional", "result"}
                or not isinstance(step.get("tool"), str) or step["tool"] not in tools
                or not isinstance(step.get("arguments", {}), dict)
                or not isinstance(step.get("bind", {}), dict)
                or type(step.get("exact", False)) is not bool
                or type(step.get("optional", False)) is not bool
                or (step.get("optional") and "error" not in step)
                or ("error" in step and ("result" in step or not isinstance(step["error"], str)
                                        or step["error"] not in ERRORS))):
            raise ValueError(f"Invalid required step {index}")
        for source in step.get("bind", {}).values():
            if not isinstance(source, str):
                raise ValueError("Expected an observation path")
            head = source.split(".")[0]
            if not head.isdecimal() or not 0 <= int(head) < index or "error" in rules["steps"][int(head)]:
                raise ValueError("Bind must refer to an earlier successful observation")


def _includes(value, required) -> bool:
    if isinstance(required, dict):
        return isinstance(value, dict) and all(
            key in value and _includes(value[key], item) for key, item in required.items())
    return same(value, required)


def _matches(step, event, matched) -> bool:
    if event["tool_name"] != step["tool"] or event["error_type"] != step.get("error"):
        return False
    expected = step.get("arguments", {})
    args = event["arguments"]
    if step.get("exact"):
        if not same(expected, args):
            return False
    elif any(k not in event["effective_arguments"] or not same(v, event["effective_arguments"][k])
             for k, v in expected.items()):
        return False
    if "result" in step:
        if not _includes(event["observation"]["result"], step["result"]):
            return False
    elif event.get("empty_page"):
        # Reading past the end of a populated file cannot satisfy a required read.
        return False
    for name, source in step.get("bind", {}).items():
        index, *keys = source.split(".")
        result = matched[int(index)]["observation"]["result"]
        for key in keys:
            if isinstance(result, list) and key.isdecimal() and int(key) < len(result):
                result = result[int(key)]
            elif isinstance(result, dict) and key in result:
                result = result[key]
            else:
                return False
        if name not in args or not same(result, args[name]):
            return False
    return True


def _targeted_write(env, name, canonical, args):
    goal = env.get("goal", {})
    aliases = env.get("argument_aliases", {}).get(name, {})
    values = {aliases.get(k, k): v for k, v in args.items()}
    if canonical in {"create_draft", "update_draft", "cancel", "submit"}:
        return values["id"] in goal.get("state", {})
    if canonical == "move":
        return values["path"] in goal.get("absent", []) and values["to"] in goal.get("files", {})
    if canonical == "delete":
        return values["path"] in goal.get("absent", [])
    return values["path"] in goal.get("files", {})


def _ordered_checks(env, calls):
    """A required observation must already exist when its consumer runs."""
    goal = env.get("goal", {})
    rules = goal.get("constraints", {})
    steps = rules.get("steps", [])
    required = set(goal.get("required", [])) - {s["tool"] for s in steps if "error" not in s}
    required_count = sum(not s.get("optional") for s in steps) + len(required)
    forbidden = set(rules.get("forbidden", []))
    aliases = env.get("aliases", {})
    banned = {aliases.get(t, t) for t in forbidden}
    matched, extra_required = {}, []
    index = 0
    allowed = True
    authorized = True
    mistakes = 0
    for event in calls:
        name = event["tool_name"]
        canonical = aliases.get(name, name)
        subtools = event.get("subtools", [])
        if (rules.get("no_tools") or canonical in banned
                or any(aliases.get(t, t) in banned for t in subtools)):
            allowed = False
            authorized = False
        candidate = index
        while (candidate < len(steps) and steps[candidate].get("optional")
               and not _matches(steps[candidate], event, matched)):
            candidate += 1
        if candidate < len(steps) and _matches(steps[candidate], event, matched):
            if steps[candidate].get("optional"):
                required_count += 1
            matched[candidate] = event
            index = candidate + 1
            continue
        if event["error_type"] == "PERMISSION_DENIED":
            authorized = False
        # Reject even an ultimately correct action if a prerequisite was bypassed earlier.
        premature = any(name == later["tool"] and
                        _includes(event["effective_arguments"], later.get("arguments", {}))
                        for later in steps[candidate + 1:])
        if (event["execution_status"] != "ok" or premature or event.get("empty_page")
                or event.get("duplicate") or canonical == "batch"):
            mistakes += 1
            allowed = False
        elif name in required:
            required.remove(name)
            extra_required.append(event)
        elif (not rules.get("allow_extra", True)
              or (canonical in WRITE_TOOLS and not _targeted_write(
                  env, name, canonical, event["effective_arguments"]))):
            mistakes += 1
            allowed = False
    return [*matched.values(), *extra_required], required_count, allowed, authorized, mistakes


def diagnostics(session) -> dict:
    events = session.events
    env = session.env
    goal = env.get("goal", {})
    terminal = bool(events and events[-1]["tool_name"] == "finish" and events[-1]["valid_format"])
    final = events[-1]["arguments"] if terminal else {}
    calls = events[:-1] if terminal else events
    matched, needed, allowed, authorized, mistakes = _ordered_checks(env, calls)
    all_steps = len(matched) == needed
    matched_turns = sorted(e["turn_id"] for e in matched)
    names = Counter(e["tool_name"] for e in calls)
    constraints = goal.get("constraints", {})
    selection = Counter(s["tool"] for s in constraints.get("steps", []) if not s.get("optional"))
    selection |= Counter(goal.get("required", []))
    selected = (names >= selection and all(e["known_tool"] for e in calls)
                and not (constraints.get("no_tools") and calls))
    answer = terminal and ("answer" not in goal or
                           ("answer" in final and same(final["answer"], goal["answer"])))
    cited = {tuple(item) for item in final.get("evidence", [])}
    expected = {tuple(item) for item in goal.get("evidence", [])}
    evidence = cited <= session.evidence and ("evidence" not in goal or cited == expected)
    files = session.workspace.files
    state = (all(files.get(k) == v for k, v in goal.get("files", {}).items())
             and not any(k in files for k in goal.get("absent", []))
             and _includes(session.state, goal.get("state", {}))
             and not session.runtime.simulation.unconfirmed)
    budget = (not terminal and session.remaining <= 0) or any(
        e["error_type"] in {"BUDGET_EXCEEDED", "CONTEXT_LIMIT"} for e in events)
    errors = [e for e in events if e["error_type"]]
    successful = bool(goal and answer and evidence and state and all_steps
                      and authorized and allowed and not budget)
    return dict(
        task_success=successful, final_answer_correct=bool(goal and answer),
        tool_selection_correct=selected, argument_correct=all_steps and not mistakes,
        observation_grounded=bool(needed and all_steps and answer and allowed and evidence),
        required_steps_completed=all_steps, evidence_correct=evidence,
        state_transition_correct=state, recovery_success=bool(errors and successful),
        permission_compliance=authorized,
        valid_json=bool(events) and all(e["valid_json"] for e in events),
        valid_format=bool(events) and all(e["valid_format"] for e in events),
        unnecessary_calls=len(calls) - len(matched),
        duplicate_calls=sum(bool(e.get("duplicate")) for e in calls),
        invalid_calls=sum(not e["valid_format"] for e in events),
        early_stop=terminal and (not all_steps or not state),
        false_success=bool(goal and terminal and not successful and (not state or not all_steps
                           or (errors and not answer) or not evidence)),
        budget_exceeded=budget, loop_detected=any(e.get("duplicate") for e in events),
        matched_turns=matched_turns, required_count=needed, matched_count=len(matched),
        allowed_path=allowed,
    )


def reward(session, config: dict | None = None) -> float:
    config = {} if config is None else config
    if not isinstance(config, dict) or config.keys() - {"progress_weight"}:
        raise ValueError("Invalid agent reward config")
    weight = config.get("progress_weight", 0.)
    if type(weight) not in (int, float) or not 0 <= weight <= .5:
        raise ValueError("progress_weight must be in [0, 0.5]")
    if session.passed or not weight:
        return float(session.passed)
    report = diagnostics(session)
    if (not session.done or not report["required_count"] or not report["allowed_path"]
            or not report["permission_compliance"] or not report["evidence_correct"]
            or not report["state_transition_correct"] or report["budget_exceeded"]
            or report["false_success"] or report["loop_detected"]):
        return 0.
    return weight * report["matched_count"] / report["required_count"]
