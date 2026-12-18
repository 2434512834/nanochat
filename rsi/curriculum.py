"""Deterministic, commutativity-disjoint curriculum for direct integer answers."""
from dataclasses import dataclass
import random
import re

from nanochat.reasoning.arithmetic import integer_answer
from scripts.kd_generate import InvalidAnswer, generate


@dataclass(frozen=True)
class Problem:
    a: int
    b: int
    level: int

    @property
    def prompt(self):
        return f"{self.a}+{self.b}="

    @property
    def answer(self):
        return str(integer_answer("addition", self.a, self.b))


def partition(seed, count, rounds):
    # Separate sampling streams keep both evaluation sets fixed as rounds grow.
    result = {name: [] for name in ["dev", "selection", *range(rounds)]}
    for level in range(3):
        rng = random.Random(seed + level)
        low, high = (10, 99) if level < 2 else (100, 999)
        seen = set()
        pool = []
        for _ in range(100000):
            a, b = sorted((rng.randint(low, high), rng.randint(low, high)))
            carry = a % 10 + b % 10 >= 10 or a % 100 // 10 + b % 100 // 10 >= 10
            if (level < 2 and carry != bool(level)) or (a, b) in seen:
                continue
            seen.add((a, b))
            pool.append(Problem(a, b, level))
            if len(pool) == count * len(result):
                break
        else:
            raise ValueError("Requested more unique problems than the curriculum supports")
        for index, rows in enumerate(result.values()):
            rows.extend(pool[index * count:(index + 1) * count])
    return result


def predict(model, tokenizer, problem, *, temperature=0, seed=42):
    # Only the prompt enters the model. No tools, gold answer or answer extraction.
    try:
        return generate(model, tokenizer, problem.prompt, 8, temperature=temperature, seed=seed)
    except InvalidAnswer:
        return None


def score(model, tokenizer, rows, check):
    correct = [0, 0, 0]
    for item in rows:
        check()
        answer = predict(model, tokenizer, item)
        correct[item.level] += int(answer == item.answer)
    return correct


def mine(model, tokenizer, rows, parent_id, seed, check):
    """Prefer model-verified positives, using exact supervision for cold starts."""
    by_level = [[], [], []]
    errors = [0, 0, 0]
    for index, item in enumerate(rows):
        check()
        greedy = predict(model, tokenizer, item)
        if greedy == item.answer:
            continue
        errors[item.level] += 1
        sample = predict(model, tokenizer, item, temperature=0.8, seed=seed + index)
        teacher = parent_id if sample == item.answer else "integer_answer"
        positive = dict(prompt=item.prompt, response=item.answer, teacher=teacher)
        negative = next((s for s in (greedy, sample) if s and re.fullmatch(r"0|[1-9][0-9]{0,5}", s)
                         and s != item.answer), None)
        by_level[item.level].append((positive, negative))
    level = errors.index(max(errors))
    kd, dpo = [], []
    for positive, negative in by_level[level]:
        kd.append(positive)
        if negative:
            dpo.append(dict(prompt=positive["prompt"], chosen=positive["response"], rejected=negative))
    return dict(errors=errors, level=level, verified=sum(r["teacher"] == parent_id for r in kd)), kd, dpo


def validation(rows, kind):
    if kind == "kd":
        return [dict(prompt=p.prompt, response=p.answer, teacher="integer_answer") for p in rows]
    return [dict(prompt=p.prompt, chosen=p.answer, rejected=str(int(p.answer) + 1)) for p in rows]
