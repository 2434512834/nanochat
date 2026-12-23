"""Fixed-budget generation, followed by independent scoring of every attempt."""

from __future__ import annotations

from .reasoning import MODES, prompt, score


def engine_draw(model, tokenizer):
    from nanochat.engine import Engine

    engine = Engine(model, tokenizer)
    stop = tokenizer.encode_special("<|assistant_end|>")
    special = {tokenizer.encode_special(name) for name in tokenizer.get_special_tokens()}

    def draw(question, budget, seed):
        prefix = tokenizer.render_for_completion({"messages": [
            {"role": "user", "content": question}, {"role": "assistant", "content": ""}]})
        if len(prefix) + budget > engine.context_policy.runtime_max_len:
            return "", 0, "context"
        emitted = []
        for step in engine.generate_steps(prefix, max_tokens=budget, temperature=0, seed=seed,
                                          enable_tools=False, pure_llm_mode=True):
            token = step.token_ids[0]
            if token in special:
                text = tokenizer.decode(emitted)
                valid = token == stop and "\ufffd" not in text
                return text, len(emitted) + 1, "eos" if valid else "invalid"
            emitted.append(token)
        return tokenizer.decode(emitted), len(emitted), "length"

    return draw


def generate(draw, question, budget, seed, correct=False):
    """Spend at most budget, including draft and EOS, without a gold answer."""
    if (type(budget) is not int or type(correct) is not bool or not isinstance(question, str)
            or not question.strip() or budget < 2 * (1 + int(correct)) or type(seed) is not int):
        raise ValueError("Invalid generation policy")
    attempts = []
    remaining = budget
    for i in range(1 + int(correct)):
        cap = budget // 2 if correct and not i else remaining
        request = question
        if i:
            request += "\n待核对草稿\n" + attempts[0]["text"] + "\n请核对条件，修正错误后按原要求重新回答。"
        text, spent, stop = draw(request, cap, seed + i)
        if (type(spent) is not int or not 0 <= spent <= cap or not isinstance(text, str)
                or stop not in ("context", "length", "eos", "invalid")
                or (spent == 0) != (stop == "context") or (stop == "length" and spent != cap)):
            raise ValueError("Invalid generation accounting")
        attempts.append(dict(text=text, used=spent, stop=stop, seed=seed + i, cap=cap))
        remaining -= spent
        if stop == "context":
            break
    return attempts


def evaluate(rows, draw, *, budget=64, seed=42, self_correction=False):
    """Decoder sees only prompt, remaining budget, and seed. No gold retries."""
    rows = list(rows)
    if not rows:
        raise ValueError("No evaluation cases")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate evaluation IDs")
    generated = [(row, mode, generate(draw, prompt(row, mode), budget, seed, self_correction))
                 for row in rows for mode in MODES]
    records, metrics = [], {}
    for row, mode, attempts in generated:
        last = attempts[-1]
        # Never accept a plausible partial answer or a non-terminal token.
        result = score(row, mode, last["text"] if last["stop"] == "eos" else "")
        if self_correction:
            first = attempts[0]
            result["draft_success"] = score(row, mode, first["text"] if first["stop"] == "eos" else "")["success"]
        records.append(dict(id=row["id"], task=row["task"], mode=mode, attempts=attempts,
                            used=sum(a["used"] for a in attempts), **result))
    for mode in MODES:
        group = [v for v in records if v["mode"] == mode]
        count = len(group)
        metrics[mode] = dict(n=count, success=sum(v["success"] for v in group),
                             outcome=sum(v["outcome_correct"] for v in group),
                             format_valid=sum(v["format_valid"] for v in group),
                             process=None if mode == "direct" else sum(v["process_correct"] for v in group),
                             eos=sum(v["attempts"][-1]["stop"] == "eos" for v in group),
                             mean_tokens=sum(v["used"] for v in group) / count)
    return records, metrics
