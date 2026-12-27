"""Shared prompt identity and input contracts for training and provenance checks."""
import hashlib
import io
import json
import math
import re
import unicodedata

from data.session_identity import SESSION_FIELDS, compact_hash, session_keys


def _unique_object(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return values


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON numbers must be finite")
    return number


def read_jsonl_snapshot(raw, path, *, skip_blank=False):
    """Parse the bytes used for provenance, splitting only at physical newlines."""
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if skip_blank and not line.strip():
                continue
            try:
                yield parse_training_row(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number} {exc}") from exc


_ROW_DECODER = json.JSONDecoder(object_pairs_hook=_unique_object, parse_float=_finite_float,
                                parse_constant=_finite_float)


def parse_training_json(raw):
    """Reject duplicate keys and nonfinite values before validating the schema."""
    if isinstance(raw, str):
        return _ROW_DECODER.decode(raw)
    return json.loads(raw, object_pairs_hook=_unique_object,
                      parse_float=_finite_float, parse_constant=_finite_float)


def parse_training_row(line):
    row = parse_training_json(line)
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    return row


def required_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty {name}")
    return value


def preference_prompt(prompt):
    """Normalize text or a complete textual conversation ending at the next request."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": required_text(prompt, "prompt")}]
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Expected a nonempty preference prompt")
    expected, started = "user", False
    for message in prompt:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("Expected role and content in each preference turn")
        required_text(message["content"], "preference turn")
        if not started and message["role"] == "system":
            continue
        if message["role"] != expected:
            raise ValueError(f"Expected {expected} in preference prompt")
        started = True
        expected = "assistant" if expected == "user" else "user"
    if expected != "assistant":
        raise ValueError("Preference prompt must end with a user turn")
    return prompt


def preference_trajectories(row):
    """Convert two assistant-led continuations into native action/observation turns."""
    branches = []
    for field in ("chosen", "rejected"):
        turns = row.get(field)
        if not isinstance(turns, list) or len(turns) % 2 != 1:
            raise ValueError("Expected two trajectories starting and ending with assistant actions")
        branch = []
        for index, turn in enumerate(turns):
            roles = ("user", "tool") if index % 2 else ("assistant",)
            if (not isinstance(turn, dict) or set(turn) != {"role", "content"}
                    or turn["role"] not in roles):
                raise ValueError("Expected alternating assistant actions and tool observations")
            branch.append(dict(role=roles[0], content=required_text(turn["content"], field)))
        branches.append(branch)
    if branches[0][::2] == branches[1][::2]:
        raise ValueError("Preference trajectories must differ in assistant actions")
    return branches


def distill_messages(row):
    if "messages" in row:
        if "response" in row or "prompt" in row:
            raise ValueError("Ambiguous distillation formats")
        messages = row["messages"]
        if (not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages)
                or messages[-1].get("role") != "assistant"):
            raise ValueError("Distillation requires a final assistant reply")
        return messages
    required_text(row.get("teacher"), "teacher")
    return [{"role": "user", "content": required_text(row.get("prompt"), "prompt")},
            {"role": "assistant", "content": required_text(row.get("response"), "response")}]


def rlvr_messages(row):
    if "messages" in row:
        messages = distill_messages({"messages": row["messages"]})
        if "prompt" in row and (len(messages) != 2 or row["prompt"] != messages[0]["content"]):
            raise ValueError("Conflicting RLVR prompt and messages")
    else:
        messages = [{"role": "user", "content": required_text(row.get("prompt"), "prompt")},
                    {"role": "assistant", "content": row.get("response", row.get("answer"))}]
    gold = required_text(messages[-1]["content"], "gold")
    if any(k in row and row[k] != gold for k in ("response", "answer")):
        raise ValueError("Conflicting RLVR answers")
    return messages


def prompt_key(text):
    normalized = unicodedata.normalize("NFKC", required_text(text, "user prompt"))
    return hashlib.sha256(" ".join(normalized.split()).encode()).digest()


def reward_question_key(text):
    """Conservative wording variants. Preserve numbers, operators, negation and case."""
    text = unicodedata.normalize("NFKC", required_text(text, "reward prompt")).strip()
    core = re.sub(r"^(?:请问|麻烦问一下|请告诉我)[,、: ]*", "", text)
    core = core.rstrip("。?! ")
    return prompt_key(core or text)


REWARD_QUESTION_NORMALIZATION = "nfkc-reward-question-v1"


def reward_question_inventory(state):
    from eval.strict import hashes

    if "reward_question_normalization" not in state and "reward_prompts" not in state:
        return set()
    values = state.get("reward_prompts")
    if (state.get("reward_question_normalization") != REWARD_QUESTION_NORMALIZATION
            or not isinstance(values, list) or len(values) != len(state["prompts"])):
        raise ValueError("Invalid normalized reward prompt inventory")
    return hashes(values)


def questions(messages, *, key=prompt_key):
    if isinstance(messages, str):
        yield key(messages)
        return
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("Invalid prompt messages")
    for message in messages:
        if message["role"] == "user":
            content = message["content"]
            if isinstance(content, list):
                content = "".join(required_text(part["text"], "prompt part") for part in content)
            yield key(content)


def _session_keys(row, messages):
    """Account for the actual transcript, including both sides of a preference."""
    if messages is None:
        return session_keys(required_text(row.get("text"), "document"), [])
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    keys, pairs, parts = set(), [], []
    pending = None
    for message in messages:
        value = message["content"]
        if isinstance(value, list):
            value = "".join(part["text"] for part in value)
        role = message["role"]
        parts.append(required_text(value, "turn"))
        if role == "user":
            pending = value
            # Observations such as tool timeouts are shared by unrelated Agent tasks.
            if "agent_metadata" not in row or not pairs:
                keys.add(("compact_prompt", compact_hash(value)))
        elif role == "assistant" and pending is not None:
            pairs.append((pending, value))
            pending = None
    if "agent_metadata" in row:
        keys.add(("compact", compact_hash("\n".join(parts))))
        return keys
    if pending is None:
        keys.update(session_keys("\n".join(parts), pairs))
    else:
        # Development prompts and online preference rows may have no labelled reply.
        keys.add(("compact", compact_hash("\n".join(parts))))
        if pairs:
            keys.update(session_keys("\n".join(parts[:-1]), pairs))
        for field in ("chosen", "rejected", "response", "answer"):
            answer = row.get(field)
            if isinstance(answer, str) and answer.strip():
                keys.update(session_keys("\n".join([*parts, answer]), [*pairs, (pending, answer)]))
    return keys


DOCUMENT_FIELDS = ("document_id", "source_document_id", "source_document")


def document_ids(row):
    """Yield stable document IDs, including every source of a derived Agent example."""
    for record in (row, row.get("agent_metadata")):
        if record is None:
            continue
        if not isinstance(record, dict):
            raise ValueError("Invalid agent_metadata")
        for field in DOCUMENT_FIELDS:
            value = record.get(field)
            if value is None:
                continue
            # Agent examples with no source documents legitimately use [].
            values = value if field == "source_document" and isinstance(value, list) else (value,)
            for item in values:
                if type(item) not in (str, int) or not str(item).strip():
                    raise ValueError(f"Invalid {field}")
                yield str(item).strip()


def validate_declared_split(row, validation):
    """Legacy rows may omit split; an explicit label must match its data role."""
    if "split" not in row:
        return
    allowed = ("val", "valid", "validation", "dev") if validation else ("train",)
    if row["split"] not in allowed:
        raise ValueError(f"Forbidden declared split {row['split']!r} for "
                         f"{'validation' if validation else 'training'} input")


class SplitGuard:
    """Register all validation identities before admitting any training source."""
    def __init__(self, mode, *, held_out=None, include_documents=False, reward=False,
                 session_isolation=False):
        self.mode = mode
        self.held_out = set() if held_out is None else held_out
        self.include_documents = include_documents
        self.reward = reward
        self.session_isolation = session_isolation

    def check(self, row, validation):
        validate_declared_split(row, validation)
        keys = {("document", value) for value in document_ids(row)}
        messages = None
        agent = row.get("agent_metadata")
        if agent is not None:
            expected = "dev" if validation else "train"
            if (not isinstance(agent, dict) or agent.get("split") != expected
                    or row.get("split", expected) != expected):
                raise ValueError(f"Agent examples must belong to {expected}, never test")
            for field in ("sample_id", "group_id", "parent_id", "semantic_cluster", "counterfactual_group"):
                value = agent.get(field)
                if value is not None:
                    if type(value) not in (str, int) or not str(value).strip() or row.get(field, value) != value:
                        raise ValueError(f"Inconsistent agent {field}")
                    namespace = {"group_id": "group", "semantic_cluster": "semantic_cluster",
                                 "counterfactual_group": "counterfactual"}.get(field, "sample")
                    keys.add((namespace, str(value).strip()))
        if self.mode == "cpt" and "order_id" in row:
            order = row["order_id"]
            if type(order) not in (str, int) or not str(order).strip():
                raise ValueError("Invalid order_id")
            keys.add(("order", str(order).strip()))
        if self.mode == "cpt" and self.include_documents:
            keys.add(("prompt", prompt_key(row["text"])))
            if self.reward:
                keys.add(("reward_question", reward_question_key(row["text"])))
        if self.mode != "cpt":
            if self.mode == "rlvr":
                if row.get("split") == "test" or (not validation and row.get("split", "train") != "train"):
                    raise ValueError("Forbidden RLVR split")
                messages = rlvr_messages(row)
            else:
                messages = row["prompt"] if self.mode == "dpo" else distill_messages(row)
            users = list(questions(messages))
            if not users:
                raise ValueError("Missing user prompt")
            if agent is not None:
                # Only the initial request identifies the task. Later user turns
                # carry observations, including generic timeouts shared by many tasks.
                users = users[:1]
            # Every turn can condition the ranked reply, even if its label is masked.
            keys.update(("prompt", item) for item in users)
            if self.reward:
                variants = list(questions(messages, key=reward_question_key))
                if agent is not None:
                    variants = variants[:1]
                keys.update(("reward_question", item) for item in variants)
        fields = {"group_id": "group", "parent_id": "sample", "sample_id": "sample",
                  "semantic_cluster": "semantic_cluster"}
        if self.session_isolation:
            keys.update(_session_keys(row, messages))
            if self.mode == "dpo" and isinstance(row.get("chosen"), list):
                context = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
                for branch in preference_trajectories(row):
                    keys.update(_session_keys(row, context + branch))
            fields.update(dict.fromkeys(SESSION_FIELDS, "conversation"))
            fields.update(family_id="group", counterfactual_group="group", counterfactual_group_id="group",
                          problem_id="problem_id")
        for field, namespace in fields.items():
            value = row.get(field)
            if value is not None:
                if type(value) not in (str, int) or not str(value).strip():
                    raise ValueError(f"Invalid {field}")
                keys.add((namespace, str(value).strip()))
        if validation:
            self.held_out.update(keys)
        elif overlap := keys & self.held_out:
            kinds = ", ".join(sorted({kind for kind, _ in overlap}))
            raise ValueError(f"Validation leakage: shared prompt, group, parent sample, document or semantic cluster ({kinds})")
        if self.session_isolation:
            return keys
