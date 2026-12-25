"""Shared prompt identity and input contracts for training and provenance checks."""
import hashlib
import io
import json
import math
import re
import unicodedata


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


class SplitGuard:
    """Register all validation identities before admitting any training source."""
    def __init__(self, mode, *, held_out=None, include_documents=False, reward=False):
        self.mode = mode
        self.held_out = set() if held_out is None else held_out
        self.include_documents = include_documents
        self.reward = reward

    def check(self, row, validation):
        keys = set()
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
            # DPO scores only the last answer. KD supervises all assistant turns.
            keys.update(("prompt", item) for item in (users[-1:] if self.mode == "dpo" else users))
            if self.reward:
                variants = list(questions(messages, key=reward_question_key))
                if agent is not None:
                    variants = variants[:1]
                keys.update(("reward_question", item) for item in (variants[-1:] if self.mode == "dpo" else variants))
        for field in ("group_id", "parent_id", "sample_id", "semantic_cluster"):
            value = row.get(field)
            if value is not None:
                if type(value) not in (str, int) or not str(value).strip():
                    raise ValueError(f"Invalid {field}")
                namespace = {"group_id": "group", "semantic_cluster": "semantic_cluster"}.get(field, "sample")
                keys.add((namespace, str(value).strip()))
        if validation:
            self.held_out.update(keys)
        elif keys & self.held_out:
            raise ValueError("Validation leakage: shared prompt, group or parent sample, or semantic cluster")
