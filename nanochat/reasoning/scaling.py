"""Bounded candidate search. Gold answers are never inputs to search."""
from collections import Counter
from dataclasses import dataclass
import unicodedata

from .answer_verification import arithmetic_goal, verify_arithmetic_answer


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def level(prompt):
    if arithmetic_goal(prompt):
        return 0.1
    if len(prompt) > 180 or any(word in prompt.lower() for word in
                                ("证明", "规划", "约束", "prove", "debug", "多步", "优化")):
        return 0.9
    return 0.5 if len(prompt) > 24 else 0.2


@dataclass(frozen=True)
class Policy:
    budget: int = 768
    candidates: int = 4
    refinements: int = 1
    direct_limit: int = 64
    consensus: int = 0

    def __post_init__(self):
        for key, value in vars(self).items():
            if type(value) is not int or value < (0 if key in ("refinements", "consensus") else 1):
                raise ValueError(f"Invalid search option {key}")
        if self.consensus and not 2 <= self.consensus <= self.candidates:
            raise ValueError("Consensus requires 2..candidates votes")
        if self.budget < 2 or self.direct_limit < 2:
            raise ValueError("Allow at least a response token and an end token")


def search(prompt, draw, policy, *, difficulty=None, seed=42, explore=False):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    d = level(prompt) if difficulty is None else difficulty
    if type(d) not in (int, float) or not 0 <= d <= 1:
        raise ValueError("Expected difficulty in [0,1]")
    goal = arithmetic_goal(prompt)
    n = policy.candidates if explore or d >= .67 else 1
    retries = policy.refinements if d >= .67 or goal else 0
    remaining = policy.budget
    first = None
    attempts, samples = 0, []

    def ranking():
        votes = Counter(s["key"] for s in samples)
        return sorted(samples, key=lambda s: (s["verified"], votes[s["key"]], s["refinement"], -s["tokens"]), reverse=True)

    for i in range(n + retries):
        if remaining < 2:
            break
        refining = i >= n
        request = prompt
        if refining:
            if not samples or ranking()[0]["verified"]:
                break
            request += "\n草稿：\n" + ranking()[0]["text"] + "\n请核对条件并修正错误，只返回最终答案。"
        cap = max(2, remaining // (n + retries - i))
        if d < .33 and not refining:
            cap = min(cap, policy.direct_limit)
        text, used = draw(request, cap, seed + i, 0.0 if i == 0 else .75)
        if type(used) is not int or not 0 <= used <= cap:
            raise ValueError("Decoder exceeded its token allowance")
        remaining -= used
        attempts += 1
        if not text or not text.strip():
            continue
        if i == 0:
            first = text
        key = normalize(text.strip() if policy.consensus else text.strip().splitlines()[-1])
        passed = bool(goal and verify_arithmetic_answer(goal, text) == "passed")
        samples.append(dict(text=text, key=key, verified=passed, tokens=used, refinement=refining))
        if passed and not explore:
            break
        if policy.consensus and not (explore or goal or refining):
            votes = Counter(s["key"] for s in samples)
            if votes[key] >= policy.consensus and votes[key] * 2 > attempts:
                break
    ranked = ranking()
    best = ranked[0] if ranked else None
    # A vote share is a proxy, not a calibrated probability.
    confidence = sum(s["key"] == best["key"] for s in samples) / attempts if best else 0.
    return dict(first=first, agreement=confidence, answer=best["text"] if best and (not goal or best["verified"]) else None,
                difficulty=d, attempts=attempts, tokens=policy.budget-remaining, samples=samples)


def decoder(model, tok):
    from nanochat.engine import Engine
    engine = Engine(model, tok)
    stop = tok.encode_special("<|assistant_end|>")
    special = {tok.encode_special(name) for name in tok.get_special_tokens()}

    def draw(prompt, cap, seed, temperature):
        prefix = tok.render_for_completion({"messages": [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": ""}]})
        cap = min(cap, model.context_policy.runtime_max_len - len(prefix))
        if cap < 2:
            return None, 0
        tokens = []
        for step in engine.generate_steps(prefix, max_tokens=cap, temperature=temperature, seed=seed,
                                          enable_tools=False):
            token = step.token_ids[0]
            if token == stop:
                text = tok.decode(tokens)
                return (None if "\ufffd" in text else text), len(tokens)+1
            if token in special:
                return None, len(tokens)+1
            tokens.append(token)
        return None, len(tokens)
    return draw
