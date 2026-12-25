"""Interactive sessions shared by online RLVR, offline KD and reference replay."""
import csv
import json

from .sandbox import check_runtime, passes
from .tools import TOOLS, Workspace, check_files, path


def _protocol_version(env):
    version = env.get("protocol_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported agent protocol version")
    return version


def transition(env, state, action):
    dest = env["transitions"].get(state, {}).get(action.strip())
    new_state = state if dest is None else dest
    observation = env.get("observations", {}).get(new_state, new_state)
    return new_state, observation if dest is not None else "Invalid action. " + observation


def validate_interactive(verifier, steps, env):
    if verifier != "agent" or steps:
        raise ValueError("Interactive agents cannot mix scripted steps with free actions")
    if type(env.get("max_steps", 64)) is not int or not 1 <= env.get("max_steps", 64) <= 256:
        raise ValueError("Invalid interactive step budget")
    if _protocol_version(env) == 2:
        from .runtime import validate_environment
        validate_environment(env, require_goal=True)
        return
    if "tools" in env:
        tools, goal = env["tools"], env["goal"]
        if not isinstance(tools, list) or not tools or set(tools) - TOOLS or "transitions" in env:
            raise ValueError("Invalid tool set")
        if (not isinstance(goal,dict) or goal.keys() - {"answer","files","absent","tests","required","evidence","project","build"}
                or not ("answer" in goal or goal.get("files") or goal.get("project") or goal.get("tests") or goal.get("absent") or goal.get("build"))):
            raise ValueError("Specify an independently checkable goal")
        if set(goal.get("required", [])) - set(tools):
            raise ValueError("Required tools must be enabled")
        if "repo_test" in tools or "build" in goal or "build" in env:
            from .repository import command
            overlay = env["build"].get("overlay")
            if overlay != goal.get("build", {}).get("overlay"):
                raise ValueError("Inconsistent editable scope")
            if overlay is not None:
                if not env["build"].get("bundle") or overlay != env["editable"] or env["files"]:
                    raise ValueError("Invalid repository overlay")
                for name in overlay:
                    path(name)
            if ("repo_test" not in tools or not env.get("editable")
                    or (overlay is None and not set(env["editable"]) <= env["files"].keys())
                    or not isinstance(goal.get("build", {}).get("expected"), str)
                    or not goal["build"]["expected"].strip()):
                raise ValueError("Missing editable files or hidden repository checks")
            if env["build"].get("bundle") != goal["build"].get("bundle"):
                raise ValueError("Public and hidden builds must share the same dependencies")
            command(env["build"])
            command(goal["build"])
        check_files(goal.get("files", {}))
        for name in [*goal.get("absent", []), *goal.get("tests", {})]:
            path(name)
        if {"python","test","sql","project_test","repo_test"}.intersection(tools) or goal.get("tests") or goal.get("project"):
            check_runtime()
        return
    if env["initial"] == env["goal"]:
        raise ValueError("Interactive agent requires a distinct goal")
    observations = env.get("observations", {})
    if (not isinstance(observations, dict) or
            not all(isinstance(s, str) and s.strip() for s in observations.values()) or
            not isinstance(env["goal"], str) or not env["goal"].strip()):
        raise ValueError("Expected a string goal and nonempty text observations")
    for actions in env["transitions"].values():
        if not isinstance(actions, dict) or not all(isinstance(a, str) and a.strip() and
                isinstance(dest, str) and dest.strip() for a, dest in actions.items()):
            raise ValueError("Expected string actions and destination states")


class Session:
    def __init__(self, env, *, episode_id=None, rollout_id=None):
        self.env = env
        self.workspace = Workspace(env) if "tools" in env else None
        self.state = env.get("initial")
        self.used = set()
        self.project_green = False
        self.build_green = False
        self.evidence = set()
        self.remaining = env.get("max_steps",64)
        self.done = self.passed = False
        self.runtime = None
        self.events = []
        if _protocol_version(env) == 2:
            from .runtime import ToolRuntime
            self.runtime = ToolRuntime(env, self.workspace, episode_id, rollout_id)
            self.state = self.runtime.simulation.records

    def diagnostics(self):
        if self.runtime is None:
            raise ValueError("Behavior diagnostics require agent protocol v2")
        from .behavior import diagnostics
        report = diagnostics(self)
        if self.done and self.runtime.pending_updates:
            # Even a lucky answer may not bypass an unseen user correction or withdrawal.
            report.update(task_success=False, early_stop=True, recovery_success=False,
                          observation_grounded=False, required_steps_completed=False)
        return report

    def reward(self, config=None):
        if self.runtime is None:
            if config:
                raise ValueError("Configurable agent rewards require protocol v2")
            return float(self.passed)
        from .behavior import reward
        value = reward(self, config)
        return 0. if self.runtime.pending_updates else value

    def verify(self, action):
        from nanochat.rewards import same
        if self.runtime is not None:
            return (self.done and self.passed
                    and same(action, dict(tool="finish", **self.events[-1]["arguments"])))
        goal, space = self.env["goal"], self.workspace
        if "answer" in goal and ("answer" not in action or not same(action["answer"],goal["answer"])):
            return False
        if not self.used.issuperset(goal.get("required", [])):
            return False
        if any(space.files.get(k) != v for k,v in goal.get("files", {}).items()):
            return False
        if any(k in space.files for k in goal.get("absent", [])):
            return False
        if goal.get("evidence"):
            cited = {(doc,line) for doc,line in action.get("evidence", [])}
            if cited != {tuple(x) for x in goal["evidence"]} or not cited <= self.evidence:
                return False
        if "project_test" in goal.get("required", []) and not self.project_green:
            return False
        if "build" in goal:
            from .repository import build
            if "overlay" in goal["build"] and not any(
                    name not in space.sources.index or text != space.sources.text(name)
                    for name, text in space.files.items()):
                return False
            if not self.build_green or not build(space.files, goal["build"])["passed"]:
                return False
        if "project" in goal and not space.project(goal["project"]):
            return False
        return all(k in space.files and passes(space.files[k],suite)
                   for k,suite in goal.get("tests", {}).items())

    def step(self, text):
        from nanochat.rewards import structured
        if self.done:
            raise ValueError("Episode already finished")
        self.remaining -= 1
        self.done = self.remaining == 0
        if self.runtime is not None:
            return self.runtime.step(self, text)
        if self.workspace is None:
            self.state, observation = transition(self.env, self.state, text)
            self.passed = self.state == self.env["goal"]
            self.done |= self.passed
            return observation
        try:
            if len(text) > 16384:
                raise ValueError("Action too long")
            action = structured(text)
            tool = action["tool"]
            if tool == "finish":
                self.done = True
                self.passed = self.verify(action)
                return "finished"
            if tool not in self.env["tools"]:
                raise ValueError("Tool unavailable")
            result = self.workspace.handle(tool,action)
            if tool in {"edit","write","move","delete"}:
                self.project_green = False
                self.build_green = False
            elif tool == "repo_test":
                self.build_green = result["passed"]
            elif tool == "project_test":
                self.project_green = result["passed"]
            observation = json.dumps({"ok":True,"result":result},ensure_ascii=False,allow_nan=False)
            if len(observation) > 4096:
                return '{"ok":false,"error":"Result too large, narrow the request"}'
            if tool == "search":
                self.evidence.update((r["id"], r["line"]) for r in result)
            elif tool == "document":
                self.evidence.update((action["id"], result["start"] + i) for i in range(len(result["data"])))
            self.used.add(tool)
            return observation
        except (TypeError, ValueError, AttributeError, ArithmeticError,
                RecursionError, LookupError, csv.Error) as error:
            message = str(error)[:180] if isinstance(error,(ValueError,KeyError)) else "Invalid arguments"
            return json.dumps({"ok":False,"error":message},ensure_ascii=False)


def verify_actions(actions, env):
    if not isinstance(actions, list) or not 0 < len(actions) <= env.get("max_steps",64):
        return False
    if _protocol_version(env) == 2 or "tools" in env:
        if env.get("interactive") is not True:
            return False
        validate_interactive("agent", [], env)
        episode = Session(env)
        for action in actions:
            if episode.done or not isinstance(action,dict):
                return False
            episode.step(json.dumps(action, ensure_ascii=False, allow_nan=False))
        return episode.passed
    state = env["initial"]
    for action in actions:
        state = env["transitions"][state][action]
    return state == env["goal"]
