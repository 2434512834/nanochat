"""Admit text demonstrations and derive supervision from verified candidate pairs."""
from collections import defaultdict

from nanochat.reasoning.arithmetic import OPERATIONS
from nanochat.reasoning.protocol import parse_completion
from nanochat.reasoning.verifier import MAX_ABS_INT, format_answer, score_completion
from nanochat.training_routes.admission import SplitGuard, distill_messages, required_text


def _visible(text):
    return isinstance(text, str) and bool(text.strip()) and not any(
        marker in text for marker in ("\ufffd", "<|", "<think>", "</think>")
    )


def _case(row):
    """Only the prompt owner can supply facts, an operation and an expected answer."""
    facts, goal = row.get("facts"), row.get("goal")
    if not isinstance(facts, dict) or not isinstance(goal, dict):
        raise ValueError("steps requires trusted facts and goal")
    kind = goal.get("kind")
    keys = {"kind", "unit"} if "unit" in goal else {"kind"}
    case = dict(output_mode="steps", task="solve", facts=facts, goal=goal)
    if kind == "addition":
        operands = {"first", "second"}
    elif kind == "net_payment":
        operands = {"first_quantity", "second_quantity", "unit_price", "discount"}
    elif kind == "arithmetic":
        operands = {"a", "b"}
        keys.add("operation")
        if row.get("arithmetic_arm") not in ("B", "C") or goal.get("operation") not in tuple(OPERATIONS):
            raise ValueError("Expected arithmetic arm B or C and a supported operation")
        case.update(task="arithmetic", arithmetic_arm=row["arithmetic_arm"])
    else:
        raise ValueError("Unknown teacher goal")
    if (set(goal) != keys or not isinstance(goal.get("unit", ""), str)
            or ("arithmetic_arm" in row and kind != "arithmetic") or set(facts) != operands
            or any(type(v) is not int or abs(v) > MAX_ABS_INT for v in facts.values())):
        raise ValueError("Invalid teacher facts or goal")
    if format_answer(case) != row["answer"].strip():
        raise ValueError("Teacher answer disagrees with the task facts")
    return case


def validate_prompt(row, *, offline=False):
    fields = {"split", "sample_id", "group_id", "parent_id", "prompt", "answer", "match", "stage"}
    method = row.get("match", "exact")
    if not _visible(row.get("prompt")) or not _visible(row.get("answer")):
        raise ValueError("Expected visible teacher prompt and answer")
    if row.get("stage", "sft") not in ("knowledge", "sft", "post_training"):
        raise ValueError("Unknown teacher stage")
    if row.get("stage") == "post_training" and method != "steps":
        raise ValueError("Post-training supervision requires steps")
    if method == "steps":
        fields.update(("facts", "goal", "arithmetic_arm"))
        _case(row)
    elif method == "last_line" and (offline or "stage" in row):
        raise ValueError("Offline and staged distillation need exact or steps verification")
    elif method not in ("exact", "last_line"):
        raise ValueError("Unknown teacher verifier")
    if set(row) - fields:
        raise ValueError("Unknown teacher prompt field")


def grade(row, text):
    """Keep legacy answer matching separate from process verification."""
    expected = required_text(row.get("answer"), "answer").strip()
    method = row.get("match", "exact")
    if method not in ("exact", "last_line", "steps"):
        raise ValueError("Unknown teacher verifier")
    if not _visible(text):
        return {"reason_code": "invalid_text"}
    if method != "steps":
        result = text if method == "exact" else text.splitlines()[-1]
        return {"reason_code": "ok" if result.strip() == expected else "wrong_final_answer"}
    case = _case(row)
    parsed = parse_completion(text, "steps")
    # The generic verifier checks typed operations but cannot judge free-form plans.
    if parsed.plan_content is not None and case.get("arithmetic_arm") != "C":
        return {"reason_code": "unverified_plan"}
    return score_completion(case, text)


def _steps(text):
    parsed = parse_completion(text, "steps")
    return [line.strip() for line in parsed.reasoning_content.splitlines() if line.strip()]


def _paired_views(views, row, ids, chosen, failures):
    """Only a checked prefix followed by a known calculation error yields a negative."""
    prompt = row["prompt"]
    steps = _steps(chosen)
    views["process"].append(dict(ids, prompt=prompt, completions=steps, labels=[1] * len(steps)))
    for draft, status in failures:
        if status["reason_code"] != "wrong_step_result":
            continue
        index = int(status["first_error_step"][1:]) - 1
        prefix = _steps(draft)[:index + 1]
        if prefix[:-1] != steps[:index]:
            continue
        # Neither a guess about later steps nor an unverified suffix is a training label.
        views["process"].append(dict(ids, prompt=prompt, completions=prefix, labels=[1] * index + [0]))
        views["dpo"].append(dict(ids, prompt=prompt, chosen=chosen, rejected=draft))
        revision = f"{prompt}\n草稿的第{index + 1}步计算错误。请纠正错误并完整重算。\n" + "\n".join(prefix)
        views["correction"].append(dict(ids, prompt=revision, response=chosen, teacher=row["teacher"]))
        break


def select_targets(rows, candidates, server_id, identity):
    """Take the first passing candidate per question in source order. Audit every attempt."""
    sources = {r["sample_id"]: r for r in rows}
    groups = defaultdict(list)
    for item in candidates:
        name = required_text(item.get("sample_id"), "sample_id")
        if (set(item) != {"sample_id", "model", "prompt", "response", "finish_reason"}
                or name not in sources or item["model"] != server_id or item["prompt"] != sources[name]["prompt"]
                or not isinstance(item["finish_reason"], str) or not isinstance(item["response"], str)):
            raise ValueError(f"Invalid or unbound teacher candidate at {name}")
        item["response"].encode()
        item["finish_reason"].encode()
        groups[name].append(item)

    files = defaultdict(list)
    rejected = []
    for row in rows:
        name, split = row["sample_id"], row["split"]
        if name not in groups:
            raise ValueError(f"No teacher candidates for {name}")
        chosen, failures = None, []
        for index, candidate in enumerate(groups[name]):
            text = candidate["response"].strip()
            status = (grade(row, text) if candidate["finish_reason"] == "stop"
                      else {"reason_code": "incomplete"})
            selected = chosen is None and status["reason_code"] == "ok"
            files["audit"].append(dict(sample_id=name, split=split, candidate=index, selected=selected, **status))
            if selected:
                chosen = text
            elif status["reason_code"] != "ok":
                failures.append((text, status))
        if chosen is None:
            rejected.append(name)
            continue
        target = dict(row, response=chosen, teacher=identity)
        files[split].append(target)
        views = defaultdict(list)
        ids = {k: row[k] for k in ("sample_id", "group_id", "parent_id", "split") if k in row}
        if row.get("stage") == "knowledge":
            views["cpt"].append(dict(ids, text=row["prompt"] + "\n" + chosen))
        elif row.get("stage") == "sft":
            views["sft"].append(dict(ids, messages=distill_messages(target)))
        if row.get("match") == "steps":
            _paired_views(views, target, ids, chosen, failures)
        for name, examples in views.items():
            files[f"{name}/{split}"].extend(examples)

    # Include derived prompts and documents, which may collide with a different source question.
    held_out = set()
    for split in ("validation", "train"):
        if not files[split]:
            raise ValueError(f"Missing teacher samples: {split}")
        for path, samples in files.items():
            if path.rsplit("/", 1)[-1] != split:
                continue
            mode = {"cpt": "cpt", "dpo": "dpo", "process": "dpo"}.get(path.split("/")[0], "distill")
            guard = SplitGuard(mode, held_out=held_out, session_isolation=True, include_documents=True)
            for sample in samples:
                guard.check(sample, split == "validation")
    return files, rejected
