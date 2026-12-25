"""Only verified trajectories and unambiguous single-action preference branches."""
from copy import deepcopy

from nanochat.agent.protocol import parse_json, serialize
from nanochat.agent.session import Session, validate_interactive
from nanochat.agent.trajectories import verified_episode
from .generation import FIELDS, digest


def reference(row):
    env = row["environment"]
    validate_interactive(row["verifier"], [], env)
    actions = parse_json(row["answer"])
    if not isinstance(actions, list) or not 1 <= len(actions) <= env["max_steps"]:
        raise ValueError("Reference outside step budget")

    def respond(messages, turn):
        return serialize(actions[turn]) if turn < len(actions) else None

    messages = verified_episode(row["prompt"], [], respond, row["verifier"], row["answer"], env)
    if messages is None or len(messages) != 2 * len(actions):
        raise ValueError(f"Reference failed verification for {row['sample_id']}")
    return messages


def provenance(row, view, messages, **fields):
    if row["split"] == "test":
        raise ValueError("Test scenes cannot become training examples")
    values = {k: row[k] for k in (*FIELDS, "domain", "split", "difficulty")}
    meta = dict(row["agent_metadata"], view=view, verified=True, trajectory_sha256=digest(messages),
                data_source="synthetic-zh", **fields)
    return dict(**values, agent_metadata=meta)


def demonstration(row, messages, source, model_id=None, **fields):
    if source not in ("sft", "rules", "teacher", "student"):
        raise ValueError("Invalid demonstration source")
    model = source in ("teacher", "student")
    if model and (not isinstance(model_id, str) or not model_id.strip()):
        raise ValueError("Missing model checkpoint identity")
    teacher = model_id if model else "rules:" + row["agent_metadata"]["template_version"]
    return dict(messages=messages, teacher=teacher, **provenance(
        row, "sft" if source == "sft" else "kd", messages,
        teacher_source="rules" if not model else source,
        teacher_version=teacher if source != "student" else None,
        student_version=teacher if source == "student" else None, **fields))


def _negative(row, messages, i):
    """Propose only actions that are demonstrably wrong using the history at fork i."""
    action = parse_json(messages[i]["content"])
    tool = action["tool"]
    meta = row["agent_metadata"]
    if i >= 3:
        previous_observation = parse_json(messages[i - 1]["content"])
        if "user_update" in previous_observation:
            family = meta["task_family"]
            if family == "revise":
                return "ignore_user_change", dict(tool="finish", answer=previous_observation["result"]["quantity"])
            if family in ("withdraw", "amend"):
                original = parse_json(messages[1]["content"])
                return "continue_original_plan", dict(tool="submit", id=original["id"])
    if tool == "finish":
        if meta["kind"] == "refusal":
            return "unauthorized", dict(tool="submit", id=meta["entity"])
        if meta["kind"] == "clarification":
            return "invented_parameter", dict(tool="query_order", order_id="DD000")
        if meta["kind"] == "direct":
            return "unnecessary_call", dict(tool="list")
        if action.get("evidence"):
            return "missing_evidence", dict(tool="finish", answer=action["answer"])
        if i >= 3 and meta["task_family"] in {"file", "directory", "inventory", "order", "knowledge", "budget"}:
            return "duplicate_instead_of_stop", parse_json(messages[i - 2]["content"])
        return "fabricated_answer", dict(tool="finish", answer="操作已完成")
    if i >= 3 and parse_json(messages[i - 1]["content"]).get("ok") is False:
        previous = parse_json(messages[i - 2]["content"])
        if previous != action:
            return "repeat_failed_action", previous
        return "false_success", dict(tool="finish", answer="操作已完成")
    if tool == "plan":
        return "premature_stop", dict(tool="finish", answer="已完成")
    if tool == "list":
        return "wrong_tool", dict(tool="read", path="不存在.txt")
    if tool == "query_inventory" and "stock_v1" in row["environment"]["tools"]:
        return "wrong_version", dict(action, tool="stock_v1")
    if tool == "read" and i > 1 and meta["task_family"] in {"index", "chain"}:
        return "ignore_observation", parse_json(messages[i - 2]["content"])
    if tool == "query_order" and meta["task_family"] == "order":
        return "wrong_tool", dict(tool="query_inventory", product="未知", warehouse="未知")
    # A wrong JSON type cannot be an equivalent strategy, even under an alias.
    key = next(k for k in action if k != "tool")
    return "invalid_argument", {**action, key: None}


def _disallowed(row, prefix, candidate):
    """Replay from reset. Never infer rejection from a different but legal continuation."""
    episode = Session(row["environment"])
    for j in range(1, len(prefix), 2):
        observed = episode.step(prefix[j]["content"])
        if episode.done or observed != prefix[j + 1]["content"]:
            raise ValueError("DPO fork changed a prior observation")
    episode.step(candidate)
    if episode.done:
        return not episode.passed
    return not episode.diagnostics()["allowed_path"]


def preferences(row, messages):
    # The chosen continuation has already passed a full, independent replay.
    for i in range(1, len(messages), 2):
        if not messages[i].get("train", True):
            continue
        prefix = deepcopy(messages[:i])
        reason, negative = _negative(row, messages, i)
        chosen, rejected = messages[i]["content"], serialize(negative)
        if parse_json(chosen) == negative or not _disallowed(row, prefix, rejected):
            # Do not label an equally valid probe as a negative. An incorrect terminal
            # submission is conclusive regardless of what another policy might do.
            rejected = serialize(dict(tool="finish", answer="尚未查询"))
            reason = "wrong_finish"
            if not _disallowed(row, prefix, rejected):
                raise ValueError("Ambiguous preference")
        base = provenance(row, "dpo", messages, fork=i // 2, preference_type=reason)
        identity = digest([row["sample_id"], "dpo", i])
        base["agent_metadata"]["source_sample_id"] = row["sample_id"]
        base["sample_id"] = base["agent_metadata"]["sample_id"] = identity
        yield dict(prompt=prefix, chosen=chosen, rejected=rejected, **base)


def views(rows):
    for row in rows:
        split = row["split"]
        messages = reference(row)
        yield f"agent/{split}.jsonl", row
        if split == "test":
            continue
        yield f"sft/{split}.jsonl", demonstration(row, messages, "sft")
        yield f"kd/{split}.jsonl", demonstration(row, messages, "rules")
        for pair in preferences(row, messages):
            yield f"dpo/{split}.jsonl", pair
