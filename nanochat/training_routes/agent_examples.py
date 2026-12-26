"""Out-of-band identity and causal label accounting for tool episodes."""

import hashlib
import json

from .admission import parse_training_row


class StageExample(tuple):
    """Preserve the existing sequence of (ids, labels) pairs for all objectives."""

    def __new__(cls, pairs, info):
        instance = super().__new__(cls, pairs)
        instance.info = info
        return instance

    def __getnewargs__(self):
        return tuple(self), self.info


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def task_key(example):
    """Plain examples constructed by older callers still use the legacy key."""
    from nanochat.rollout import prompt
    info = getattr(example, "info", {})
    return info["identity"] if "identity" in info else prompt(example)


def bind_task(example, row, task, tasks, domains, declared):
    from nanochat.rollout import prompt

    domain = row.get("domain", task[0])
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("Expected a nonempty task domain")
    sample = row.get("sample_id", row.get("agent_metadata", {}).get("sample_id"))
    identity = digest([sample, prompt(example), task, row.get("answer"), row.get("response"),
                       example[0][1], domain, row.get("agent_metadata")])
    if sample is not None:
        if type(sample) not in (int, str) or not str(sample).strip():
            raise ValueError("Invalid task sample_id")
        if declared.setdefault(str(sample), identity) != identity:
            raise ValueError(f"Conflicting task definitions for sample_id {sample}")
    if tasks.setdefault(identity, task) != task or domains.setdefault(identity, domain) != domain:
        raise ValueError("Conflicting task identity")
    return StageExample(example, dict(getattr(example, "info", {}), identity=identity,
                                      sample_id=sample, domain=domain))


def clean_messages(messages, mode):
    """Remove the data-only training flag before strict v1 chat serialization."""
    clean, skip = [], set()
    for message in messages:
        m = message.copy()
        if "train" in m:
            flag = m.pop("train")
            if m.get("role") != "assistant" or type(flag) is not bool:
                raise ValueError("train is a boolean assistant-only field")
            if not flag:
                skip.add(len(clean))
        clean.append(m)
    if len(clean)-1 in skip:
        raise ValueError(f"A {mode} target cannot be marked train=false")
    return clean, skip


def _argument_count(tok, tokens, text):
    """Count BPE tokens intersecting a top-level argument value, once per token."""
    decoder = json.JSONDecoder()
    start = text.index("{") + 1
    intervals = []
    while True:
        while text[start] in " \r\n\t,":
            start += 1
        if text[start] == "}":
            break
        name, start = decoder.raw_decode(text, start)
        start = text.index(":", start) + 1
        while text[start].isspace():
            start += 1
        _, end = decoder.raw_decode(text, start)
        if name not in {"tool", "answer", "evidence"}:
            intervals.append((len(text[:start].encode()), len(text[:end].encode())))
        start = end
    pos = count = 0
    for token in tokens:
        end = pos + len(tok.decode_single_token_bytes(token))
        count += any(left < end and right > pos for left, right in intervals)
        pos = end
    return count


def agent_mask(tok, messages, ids, mask, skip, mode):
    """Check token boundaries after rendering. Never infer roles from JSON text."""
    a, z = (tok.encode_special(f"<|assistant_{s}|>") for s in ("start", "end"))
    starts = iter(i for i, value in enumerate(ids) if value == a)
    ends = iter(i for i, value in enumerate(ids) if value == z)
    stats = dict(action_tokens=0, argument_tokens=0, answer_tokens=0,
                 observation_tokens=0, valid_action_count=0, valid_episode_count=0)
    seen_action = False
    for index, message in enumerate(messages):
        if message["role"] == "user" and seen_action:
            stats["observation_tokens"] += len(tok.encode(message["content"]))
        if message["role"] != "assistant":
            continue
        seen_action = True
        first, end = next(starts) + 1, next(ends)
        if index in skip:
            mask[first:end+1] = [0] * (end + 1 - first)
        if mode != "distill" or not mask[end]:
            continue
        content = message["content"]
        action = parse_training_row(content)
        if not isinstance(action.get("tool"), str) or not action["tool"].strip():
            raise ValueError("Missing tool name in supervised agent action")
        if action["tool"] == "finish":
            stats["answer_tokens"] += end - first + 1
            stats["valid_episode_count"] += 1
        else:
            stats["action_tokens"] += end - first + 1
            stats["argument_tokens"] += _argument_count(tok, ids[first:end], content)
            stats["valid_action_count"] += 1
    if mode == "distill" and (stats["valid_episode_count"] != 1 or
                              parse_training_row(messages[-1]["content"]).get("tool") != "finish"):
        raise ValueError("A supervised agent episode must end at its only trained finish")
    return stats


def attach_metadata(row, example, stats):
    meta = row["agent_metadata"]
    level, family = meta["difficulty"], meta["task_family"]
    if type(level) is not int or not 0 <= level <= 9 or not isinstance(family, str) or not family.strip():
        raise ValueError("Invalid agent difficulty or task family")
    targets = sum(t != -100 for _, labels in example for t in labels)
    stats.update(supervised_tokens=targets, masked_tokens=sum(len(y) for _, y in example)-targets)
    budget = meta.get("token_budget")
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("Invalid Agent token budget")
    return StageExample(example, dict(family=family, level=level, stats=stats, token_budget=budget,
                                      sample_id=meta.get("sample_id")))
