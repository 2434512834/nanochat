"""Bounded v2 action execution. Only JSON observations cross the model boundary."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from time import perf_counter
from uuid import uuid4

from nanochat.rewards import schema_validator

from .behavior import validate_goal
from .protocol import (
    ActionError, ERRORS, FINISH, RETRYABLE, action_format, action_payload, parse_json, serialize, tool_definitions,
    validate_arguments,
)
from .simulation import Simulation


def _permissions(values):
    if not isinstance(values, list) or not all(v in ("read", "write") for v in values):
        raise ValueError("Expected a list of read/write permissions")
    return set(values)


def validate_environment(env: dict, *, require_goal: bool) -> list[dict]:
    if (env.get("interactive") is not True or "tools" not in env
            or env.keys() & {"transitions", "build", "public_tests", "editable"}):
        raise ValueError("v2 accepts only offline interactive tool environments")
    action_format(env)
    definitions = tool_definitions(env)
    for field, minimum, limit in (("max_steps", 1, 256), ("max_tool_calls", 0, 1024), ("max_retries", 0, 256)):
        value = env.get(field, minimum)
        if type(value) is not int or not minimum <= value <= limit:
            raise ValueError(f"Invalid {field}")
    _permissions(env.get("permissions", ["read"]))
    changes = env.get("permission_changes", {})
    if not isinstance(changes, dict):
        raise ValueError("Invalid permission changes")
    for turn, values in changes.items():
        if not isinstance(turn, str) or not turn.isdecimal() or str(int(turn)) != turn or int(turn) < 1:
            raise ValueError("Expected a positive permission change turn")
        _permissions(values)
    updates = env.get("user_updates", {})
    if not isinstance(updates, dict):
        raise ValueError("Expected a schedule of user messages")
    for turn, message in updates.items():
        if (not isinstance(turn, str) or not turn.isdecimal() or str(int(turn)) != turn
                or not 1 <= int(turn) < env.get("max_steps", 64)):
            raise ValueError("User updates need a nonterminal turn and room for the next reply")
        if not isinstance(message, str) or not message.strip() or len(serialize(message)) > 512:
            raise ValueError("Expected a nonempty user update of at most 512 JSON characters")
    for key in ("confirmed", "timeout_after_submit"):
        if type(env.get(key, False)) is not bool:
            raise ValueError(f"Invalid {key}")
    faults = env.get("faults", {})
    if not isinstance(faults, dict) or any(
            tool not in env["tools"] or not isinstance(values, list)
            or any(v is not None and (not isinstance(v, str) or v not in ERRORS) for v in values)
            for tool, values in faults.items()):
        raise ValueError("Invalid simulation fault schedule")
    if not isinstance(env.get("state", {}), dict):
        raise ValueError("Invalid simulated state")
    if require_goal or "goal" in env:
        validate_goal(env)
    return definitions


def _output(result, user_update=None):
    observation = {"ok": True, "result": result}
    if user_update is not None:
        observation["user_update"] = user_update
    if len(serialize(observation)) > 4096:
        raise ActionError("RESULT_TOO_LARGE", "Narrow the request")
    return observation


def _record_evidence(session, tool, args, result):
    if tool == "search":
        session.evidence.update((r["id"], r["line"]) for r in result)
    elif tool == "document":
        session.evidence.update((args["id"], result["start"] + i) for i in range(len(result["data"])))


class ToolRuntime:
    def __init__(self, env, workspace, episode_id, rollout_id):
        self.definitions = {d["name"]: d for d in validate_environment(env, require_goal=False)}
        self.env = env
        self.simulation = Simulation(env, workspace)
        self.episode_id = episode_id if episode_id is not None else uuid4().hex
        self.rollout_id = rollout_id if rollout_id is not None else uuid4().hex
        self.permissions = _permissions(env.get("permissions", ["read"]))
        self.pending_updates = dict(env.get("user_updates", {}))
        self.remaining_calls = env.get("max_tool_calls", env.get("max_steps", 64) * 4)
        self.attempts = Counter()
        self.seen = {}
        self.retries = Counter()
        self.revision = 0

    def _arguments(self, action, event):
        if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
            raise ActionError("MISSING_ARGUMENT", "Expected a tool name")
        name = action["tool"]
        args = {k: v for k, v in action.items() if k != "tool"}
        event.update(tool_name=name, arguments=args, effective_arguments=args)
        if name != "finish" and name not in self.definitions:
            raise ActionError("UNKNOWN_TOOL")
        event["known_tool"] = True
        spec = FINISH if name == "finish" else self.definitions[name]["parameters"]
        effective = validate_arguments(spec, args)
        if name == "finish" and any(type(pair[1]) is not int for pair in effective.get("evidence", [])):
            raise ActionError("TYPE_ERROR", "Evidence lines must be integers")
        event.update(valid_format=True, effective_arguments=effective)
        aliases = self.env.get("argument_aliases", {}).get(name, {})
        return name, self.env.get("aliases", {}).get(name, name), {
            aliases.get(k, k): v for k, v in effective.items()}

    def _authorize(self, name, canonical):
        if (self.definitions[name]["permission"] not in self.permissions
                or (canonical in {"submit", "cancel"} and not self.env.get("confirmed"))):
            raise ActionError("PERMISSION_DENIED")

    def _admit(self, name, canonical, args, event):
        self._authorize(name, canonical)
        # Equivalent aliases and omitted defaults cannot evade the retry cap.
        key = (self.revision, canonical, json.dumps(args, allow_nan=False, sort_keys=True))
        if key in self.seen:
            if self.seen[key] not in RETRYABLE:
                event["duplicate"] = True
                raise ActionError("DUPLICATE_CALL")
            if self.retries[key] >= self.env.get("max_retries", 1):
                event["duplicate"] = True
                raise ActionError("BUDGET_EXCEEDED", "Retry budget exhausted")
            self.retries[key] += 1
        self.seen[key] = None
        index = self.attempts[name]
        self.attempts[name] += 1
        faults = self.env.get("faults", {}).get(name, [])
        if index < len(faults) and faults[index]:
            self.seen[key] = faults[index]
            raise ActionError(faults[index])
        return key

    def _execute(self, call, user_update=None):
        name, canonical, args = call
        start = perf_counter()
        simulation = self.simulation
        write = self.definitions[name]["side_effect"]
        if write:
            # Virtual files and draft records use copy-on-write. Restore their previous
            # references when validation or local timing fails before acknowledgement.
            files = simulation.workspace.files
            records = simulation.records.copy()
        try:
            result = simulation.handle(canonical, args)
            if not schema_validator(serialize(self.definitions[name]["result_schema"])).is_valid(result):
                raise ActionError("TYPE_ERROR", "Invalid simulated result type")
            # Reserve the full envelope before acknowledging a write or recording evidence.
            observation = _output(result, user_update)
            if perf_counter() - start > self.definitions[name]["timeout"]:
                raise ActionError("TIMEOUT")
        except (ValueError, KeyError, TypeError, ArithmeticError, RecursionError, csv.Error) as exc:
            if write:
                if (canonical == "submit" and isinstance(exc, ActionError)
                        and exc.code == "TIMEOUT" and args["id"] in simulation.unconfirmed):
                    # This simulated failure is explicitly *after* the state transition.
                    self.revision += 1
                else:
                    simulation.workspace.files = files
                    simulation.records.clear()
                    simulation.records.update(records)
            if isinstance(exc, ActionError):
                raise
            raise ActionError("NOT_FOUND" if isinstance(exc, KeyError) else "INVALID_ARGUMENT") from exc
        return observation["result"]

    def _batch(self, args, event, user_update):
        calls = []
        for action in args["calls"]:
            try:
                name, canonical, values = self._arguments(action, {})
            except ActionError:
                event["valid_format"] = False
                raise
            if canonical in {"finish", "batch", "plan"} or self.definitions[name]["side_effect"]:
                raise ActionError("PERMISSION_DENIED", "Only independent read calls are permitted")
            self._authorize(name, canonical)
            calls.append((name, canonical, values))
        event["subtools"] = [name for name, _, _ in calls]
        for call in calls:
            self._admit(*call, event)
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            results = list(pool.map(self._execute, calls))
        if perf_counter() - start > self.definitions[event["tool_name"]]["timeout"]:
            raise ActionError("TIMEOUT")
        return _output(results, user_update), list(zip(calls, results))

    def _run(self, session, text, event, user_update):
        reply = parse_json(text)
        event["valid_json"] = True
        action = action_payload(reply, action_format(self.env))
        name, canonical, args = self._arguments(action, event)
        if name == "finish":
            session.done = True
            return _output("finished")
        count = len(args["calls"]) if canonical == "batch" else int(canonical != "plan")
        if self.remaining_calls < count:
            raise ActionError("BUDGET_EXCEEDED", "Tool call budget exhausted")
        self.remaining_calls -= count
        key = self._admit(name, canonical, args, event)
        try:
            if canonical == "batch":
                observation, outcomes = self._batch(args, event, user_update)
            else:
                result = self._execute((name, canonical, args), user_update)
                if canonical in {"read", "document", "query_table"} and result["total"] and not result["data"]:
                    event["empty_page"] = True
                observation, outcomes = {"ok": True, "result": result}, [((name, canonical, args), result)]
        except ActionError as exc:
            self.seen[key] = exc.code
            raise
        if self.definitions[name]["side_effect"]:
            self.revision += 1
        session.used.add(name)
        for (public, tool, values), result in outcomes:
            session.used.add(public)
            _record_evidence(session, tool, values, result)
            if tool == "get_status":
                self.simulation.unconfirmed.discard(values["id"])
        return observation

    def step(self, session, text: str) -> str:
        start = perf_counter()
        turn = len(session.events) + 1
        changes = self.env.get("permission_changes", {})
        if str(turn) in changes:
            self.permissions = _permissions(changes[str(turn)])
        event = dict(
            episode_id=self.episode_id, rollout_id=self.rollout_id, turn_id=turn,
            call_id=f"{self.rollout_id}:{turn}", tool_name=None, arguments={}, effective_arguments={},
            permission_state=sorted(self.permissions), remaining_budget=session.remaining,
            valid_json=False, known_tool=False, valid_format=False, execution_status="ok", error_type=None,
        )
        scheduled = self.pending_updates.get(str(turn))
        try:
            observation = self._run(session, text, event, scheduled)
        except (ActionError, RecursionError) as exc:
            code = exc.code if isinstance(exc, ActionError) else "INVALID_ARGUMENT"
            event.update(execution_status="error", error_type=code)
            observation = {"ok": False, "error": str(exc)[:180] or code, "error_type": code}
        if not session.done and scheduled is not None:
            # Never promote a similarly named field nested in an untrusted tool result.
            observation["user_update"] = self.pending_updates.pop(str(turn))
        event.update(observation=observation, terminal_state=session.done,
                     remaining_tool_calls=self.remaining_calls, elapsed_seconds=perf_counter() - start)
        session.events.append(event)
        if session.done:
            session.passed = session.diagnostics()["task_success"]
        return serialize(observation)
