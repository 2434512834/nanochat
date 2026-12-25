"""Bounded candidate search. Gold answers are never inputs to search."""
from collections import Counter
from dataclasses import dataclass
import math
import unicodedata

from .answer_verification import arithmetic_goal, verify_arithmetic_answer


RANKINGS = ("vote", "first", "latest", "verifier")
VERIFICATIONS = ("arithmetic", "public", "off")


@dataclass(frozen=True)
class Verdict:
    """An explicit proof, contradiction, or lack of a supported public check."""
    status: str
    issue: str | None = None

    def __post_init__(self):
        if self.status not in ("passed", "failed", "uncertain"):
            raise ValueError("Unknown verification status")
        if self.status == "passed":
            if self.issue is not None:
                raise ValueError("A passed verdict cannot contain an issue")
        elif not isinstance(self.issue, str) or not self.issue.strip() or len(self.issue) > 256:
            raise ValueError("Expected a short diagnostic for an unsuccessful check")


def _verdict(goal, check, text, *, require_explicit):
    if goal:
        status = verify_arithmetic_answer(goal, text)
        if status == "uncertain":
            return Verdict(status, "格式不符，只返回一个整数，不要附加解释或单位。")
        if status == "failed":
            return Verdict(status, "计算结果不符，请核对运算符和正负号，重新计算并只返回一个整数。")
        return Verdict(status)
    result = check(text)
    if isinstance(result, Verdict):
        return result
    if require_explicit:
        raise ValueError("Public verification requires an explicit verdict")
    # Existing deterministic plan checkers use None for success and a string for failure.
    return Verdict("passed") if result is None else Verdict("failed", result)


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
    routing: str = "adaptive"
    ranking: str = "vote"
    verification: str = "arithmetic"
    refinement_source: str = "best"
    early_stop: bool = True
    patience: int = 0
    verifier_budget: int = 0
    verifier_head: str | None = None
    verifier_dir: str | None = None
    verifier_step: int | None = None

    def __post_init__(self):
        for key in ("budget", "candidates", "refinements", "direct_limit", "consensus", "patience", "verifier_budget"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid search option {key}")
        if self.candidates < 1 or type(self.early_stop) is not bool:
            raise ValueError("Expected positive candidates and a boolean early_stop")
        if self.consensus and not 2 <= self.consensus <= self.candidates:
            raise ValueError("Consensus requires 2..candidates votes")
        if self.consensus and self.ranking != "vote":
            raise ValueError("Consensus requires vote ranking")
        if self.budget < 2 or self.direct_limit < 2:
            raise ValueError("Allow at least a response token and an end token")
        if self.routing not in ("adaptive", "fixed") or self.ranking not in RANKINGS:
            raise ValueError("Unknown routing or ranking policy")
        if self.verification not in VERIFICATIONS or self.refinement_source not in ("best", "latest"):
            raise ValueError("Unknown verification or refinement policy")
        if self.patience > self.refinements:
            raise ValueError("Patience cannot exceed the refinement count")
        for path in (self.verifier_head, self.verifier_dir):
            if path is not None and (not isinstance(path, str) or not path.strip()):
                raise ValueError("Expected a non-empty verifier path")
        if (self.verifier_dir is None) != (self.verifier_step is None):
            raise ValueError("Specify both verifier directory and step")
        if self.verifier_step is not None and (type(self.verifier_step) is not int or self.verifier_step < 0):
            raise ValueError("Expected a non-negative verifier step")
        if self.ranking == "verifier":
            if not self.verifier_budget:
                raise ValueError("Verifier ranking needs an explicit positive verifier budget")
        elif self.verifier_budget or self.verifier_head or self.verifier_dir:
            raise ValueError("Verifier options require verifier ranking")


def _best_sample(samples, ranking, votes):
    # Only a verified draft can win a constrained search, regardless of ranker.
    if ranking in ("first", "latest"):
        ordered = samples if ranking == "first" else reversed(samples)
        return max(ordered, key=lambda sample: sample["verified"])
    if ranking == "verifier":
        return max(samples, key=lambda sample: (sample["verified"], sample["score"]))
    return max(samples, key=lambda sample: (
        sample["verified"], votes[sample["key"]], sample["refinement"], -sample["tokens"],
    ))


def revision_prompt(prompt, draft, issue=None):
    """Keep training examples and search feedback in the same format."""
    request = prompt + "\n草稿：\n" + draft
    if issue:
        request += "\n检查反馈：" + issue
    return request + "\n请核对条件并修正错误，只返回最终答案。"


def search(prompt, draw, policy, *, difficulty=None, seed=42, explore=False, scorer=None, check=None):
    """A scorer sees only (prompt, candidate, remaining input tokens) and returns (score, cost).

    (None, 0) denotes a candidate that cannot fit the verifier budget or context.
    Only completed, scored candidates participate in verifier ranking.
    Optional check(text) returns a Verdict based only on public constraints.
    Legacy deterministic checks may return None or a short failure message.
    Failed and uncertain drafts can be revised but never returned.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    if (policy.ranking == "verifier") != (scorer is not None):
        raise ValueError("Supply a scorer exactly when using verifier ranking")
    d = level(prompt) if difficulty is None else difficulty
    if type(d) not in (int, float) or not 0 <= d <= 1:
        raise ValueError("Expected difficulty in [0,1]")
    goal = arithmetic_goal(prompt) if policy.verification != "off" else None
    if check is not None and (not callable(check) or goal or policy.verification == "public"):
        raise ValueError("Use a single verification method per task")
    if policy.verification == "public" and not goal:
        from .zh_verification import public_check
        check = public_check(prompt)
    constrained = bool(goal) or check is not None
    full = policy.routing == "fixed" or d >= .67
    n = policy.candidates if explore or full else 1
    retries = policy.refinements if full or constrained else 0
    remaining = policy.budget
    verifier_tokens = 0
    scores = {}
    votes = Counter()
    first = None
    trace, samples = [], []
    stable = 0
    reason = "completed"

    for i in range(n + retries):
        if remaining < 2:
            reason = "budget"
            break
        if scorer is not None and verifier_tokens == policy.verifier_budget:
            reason = "verifier_limit"
            break
        refining = i >= n
        request = prompt
        if refining:
            if not samples:
                reason = "no_draft"
                break
            best = _best_sample(samples, policy.ranking, votes)
            if policy.early_stop and best["verified"]:
                reason = "verified"
                break
            draft = best if policy.refinement_source == "best" else samples[-1]
            request = revision_prompt(prompt, draft["text"], draft.get("issue"))
        cap = max(2, remaining // (n + retries - i))
        if policy.routing == "adaptive" and d < .33 and not refining:
            cap = min(cap, policy.direct_limit)
        text, used = draw(request, cap, seed + i, 0.0 if i == 0 else .75)
        if type(used) is not int or not 0 <= used <= cap:
            raise ValueError("Decoder exceeded its token allowance")
        if text is not None and (not isinstance(text, str) or (text and not used)):
            raise ValueError("Expected a decoded string with a positive token count")
        remaining -= used
        attempt = dict(phase="refinement" if refining else "candidate", seed=seed + i,
                       cap=cap, tokens=used, verifier_tokens=0, accepted=False)
        trace.append(attempt)
        if not used:
            reason = "context"
            break
        if not text or not text.strip():
            stable = 0
            continue
        if i == 0:
            first = text
        key = normalize(text.strip() if policy.consensus or check is not None else text.strip().splitlines()[-1])
        verdict = (_verdict(goal, check, text, require_explicit=policy.verification == "public")
                   if constrained else None)
        passed = verdict is not None and verdict.status == "passed"
        sample = dict(text=text, key=key, verified=passed, tokens=used, refinement=refining)
        if verdict is not None:
            sample.update(issue=verdict.issue, verification_status=verdict.status)
            attempt["verification_status"] = verdict.status
        if scorer is not None:
            if text not in scores:
                allowance = policy.verifier_budget - verifier_tokens
                score, cost = scorer(prompt, text, allowance)
                if score is None and type(cost) is int and cost == 0:
                    reason = "verifier_limit"
                    break
                if (type(cost) is not int or not 0 < cost <= allowance
                        or type(score) not in (int, float) or not math.isfinite(score)):
                    raise ValueError("Invalid verifier score or token count")
                verifier_tokens += cost
                attempt["verifier_tokens"] = cost
                scores[text] = score
            sample["score"] = scores[text]
        attempt["accepted"] = not constrained or passed
        samples.append(sample)
        votes[key] += 1
        if not policy.early_stop or explore:
            continue
        if passed:
            reason = "verified"
            break
        if policy.consensus and not (constrained or refining):
            if votes[key] >= policy.consensus and votes[key] * 2 > len(trace):
                reason = "consensus"
                break
        if refining and policy.patience:
            stable = stable + 1 if normalize(text) == normalize(draft["text"]) else 0
            if stable >= policy.patience:
                reason = "stable"
                break
    best = _best_sample(samples, policy.ranking, votes) if samples else None
    # A vote share is a proxy, not a calibrated probability.
    selected = best if best and (not constrained or best["verified"]) else None
    confidence = votes[selected["key"]] / len(trace) if selected else 0.
    return dict(first=first, agreement=confidence, answer=selected["text"] if selected else None,
                verified=bool(selected and selected["verified"]),
                difficulty=d, attempts=len(trace), tokens=policy.budget-remaining, samples=samples,
                verifier_tokens=verifier_tokens, stop_reason=reason, trace=trace)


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
