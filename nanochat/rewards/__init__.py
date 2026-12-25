"""Deterministic task verifiers. The environment comes from trusted dataset rows."""
import json
import operator
import subprocess
from abc import ABC, abstractmethod
from collections import Counter
from functools import lru_cache

from .math_expr import equivalent
from nanochat.agent.sandbox import passes


def structured(text):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate JSON keys")
        return dict(pairs)
    obj = json.loads(text, object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


class RewardVerifier(ABC):
    @abstractmethod
    def verify(self, prompt, response, reference, environment):
        """Return a binary judgement for a complete response."""


class MathVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        return equivalent(reference, response, environment)


class CodeVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        return passes(response, environment)


class LogicVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        values = structured(response)
        domains = environment["domains"]
        if not domains or not isinstance(values, dict) or values.keys() != domains.keys():
            return False
        if any(not any(same(v, item) for item in domains[k]) for k,v in values.items()):
            return False
        ops = {"lt":operator.lt, "le":operator.le, "eq":same, "ne":lambda a,b: not same(a,b)}
        return bool(environment["constraints"]) and all(ops[op](values[a], values[b])
            for a, op, b in environment["constraints"])


class CalculationVerifier(RewardVerifier):
    """Recompute the complete dependency chain from trusted inputs."""
    def verify(self, prompt, response, reference, environment):
        from fractions import Fraction
        data = structured(response)
        steps = environment["operations"]
        values = [Fraction(str(n)) for n in environment["inputs"]]
        if not 1 <= len(steps) <= 64 or not values or not isinstance(data, dict):
            return False
        if data.keys() != {"steps", "unit"} or data["unit"] != environment["unit"]:
            return False
        answers = data["steps"]
        if not isinstance(answers, list) or len(answers) != len(steps):
            return False
        ops = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
        for (a, op, b), result in zip(steps, answers):
            if any(type(i) is not int or not 0 <= i < len(values) for i in (a,b)):
                return False
            expected = ops[op](values[a], values[b])
            if max(expected.numerator.bit_length(), expected.denominator.bit_length()) > 512:
                return False
            if type(result) not in (str, int) or str(result) != str(expected):
                return False
            values.append(expected)
        return True


class EvidenceVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        data = structured(response)
        if not isinstance(data, dict) or data.keys() != {"answer", "citations"}:
            return False
        if not same(data["answer"], environment["answer"]):
            return False
        expected = environment["citations"]
        if not expected:
            return data["answer"] is None and data["citations"] == []
        citations = data["citations"]
        if not isinstance(citations, list) or len(citations) != len(expected):
            return False
        return (all(isinstance(c, str) and c in environment["sources"] for c in citations)
                and len(set(citations)) == len(expected) and set(citations) == set(expected))


class InstructionVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        checks = {"contains":lambda s:s in response, "exclude":lambda s:s not in response,
                  "prefix":response.startswith, "suffix":response.endswith,
                  "max_chars":lambda n:len(response)<=n, "min_chars":lambda n:len(response)>=n,
                  "lines":lambda n:len(response.splitlines())==n}
        return bool(environment["rules"]) and all(checks[k](v) for k,v in environment["rules"])


@lru_cache(maxsize=128)
def schema_validator(raw):
    from jsonschema import Draft202012Validator
    schema = json.loads(raw)
    def local_only(obj):
        if isinstance(obj, list):
            return all(map(local_only, obj))
        return not isinstance(obj, dict) or (not (obj.keys() & {"$ref","$dynamicRef","$recursiveRef"})
                                             and all(map(local_only, obj.values())))
    if not local_only(schema):
        raise ValueError("Use a self-contained JSON schema without references")
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


class JsonVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        data = structured(response)
        if "schema" in environment:
            return schema_validator(json.dumps(environment["schema"])).is_valid(data)
        return same(data, structured(reference))


class ToolVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        call = structured(response)
        if not same(call, environment["call"]):
            return False
        args = call["args"]
        tools = {"add":operator.add, "subtract":operator.sub, "multiply":operator.mul,
                 "lookup":lambda k:environment["table"][k]}
        return same(tools[call["name"]](*args), environment["result"])


class ConversationVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        # Closed questions have a trusted complete answer. A mention alone
        # cannot establish who did what, even when there is no deny list.
        def answer(text):
            text = text.strip()
            return text[:-1].rstrip() if text.endswith(("。", ".")) else text

        history = [m["content"] for m in prompt if m["role"] == "user"]
        remembered = environment["remember"]
        return (isinstance(reference, str) and bool(answer(reference)) and answer(response) == answer(reference)
                and isinstance(remembered, list) and bool(remembered)
                and all(type(index) is int and 0 <= index < len(history)
                        and isinstance(fact, str) and fact.strip()
                        and fact in history[index] and fact in response for index, fact in remembered)
                and not any(s in response for s in environment.get("contradictions", [])))


class FactVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        data = structured(response)
        # The annotated reference binds the answer to its supporting span.
        # Other spans from an allowed source can state the opposite relation.
        if (not isinstance(data, dict) or data.keys() != {"answer", "source", "quote"}
                or not all(isinstance(v, str) and v.strip() for v in data.values())
                or data != structured(reference) or data["answer"] != environment["answer"]):
            return False
        source = environment["sources"][data["source"]]
        return isinstance(source, str) and data["answer"] in data["quote"] and data["quote"] in source


class AgentVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        from nanochat.agent.session import verify_actions
        return verify_actions(structured(response), environment)


class ProcessVerifier(RewardVerifier):
    def progress(self, response, env):
        lines = response.splitlines()
        steps = env["steps"]
        if not steps or len(lines)>len(steps):
            return 0.
        matched = 0
        for line, expected in zip(lines, steps):
            if line.strip() not in expected:
                break
            matched += 1
        return matched / len(steps)

    def verify(self, prompt, response, reference, environment):
        return self.progress(response, environment) == 1.


class AlgebraProcessVerifier(RewardVerifier):
    """Score the verified prefix of a bounded polynomial derivation."""

    def inspect(self, response, environment):
        expected = environment["steps"]
        if (not isinstance(expected, list) or not 1 <= len(expected) <= 64
                or any(not isinstance(step, str) for step in expected)):
            raise ValueError("Algebra process needs 1 to 64 trusted step expressions")
        steps = response.strip().splitlines()
        matched = 0
        for answer, target in zip(steps, expected):
            try:
                if not equivalent(target, answer, {}):
                    break
            except (ArithmeticError, ValueError, SyntaxError, RecursionError):
                break
            matched += 1
        complete = matched == len(expected) == len(steps)
        return dict(matched=matched, expected=len(expected), complete=complete,
                    first_invalid_step=None if complete else matched + 1)

    def progress(self, response, environment):
        report = self.inspect(response, environment)
        if report["matched"] == report["expected"] and not report["complete"]:
            return 0.
        return report["matched"] / report["expected"]

    def verify(self, prompt, response, reference, environment):
        return self.inspect(response, environment)["complete"]


class PreferenceVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        votes = Counter(environment["votes"])
        return votes[response] > len(environment["votes"])/2


class StrictDecimalVerifier(RewardVerifier):
    def verify(self, prompt, response, reference, environment):
        from decimal import Decimal
        import re
        pair = (response.strip(), reference.strip())
        return all(len(s) <= 256 and re.fullmatch(r"[+-]?[0-9]+(?:[.][0-9]+)?", s)
                   for s in pair) and Decimal(pair[0]) == Decimal(pair[1])


class ChineseVerifier(RewardVerifier):
    def progress(self, response, environment):
        from .zh import closed_reward
        return closed_reward(response, environment)

    def verify(self, prompt, response, reference, environment):
        return self.progress(response, environment) == 1


VERIFIERS = dict(zh_rubric=ChineseVerifier(), calculation=CalculationVerifier(), evidence=EvidenceVerifier(), numeric_strict=StrictDecimalVerifier(), math=MathVerifier(), code=CodeVerifier(), logic=LogicVerifier(),
                 instruction=InstructionVerifier(), json=JsonVerifier(), tool=ToolVerifier(),
                 conversation=ConversationVerifier(), fact=FactVerifier(), agent=AgentVerifier(),
                 process=ProcessVerifier(), algebra_process=AlgebraProcessVerifier(), preference=PreferenceVerifier())
NAMES = ("exact", "numeric_last", *VERIFIERS)


def score(name, prompt, response, reference, environment):
    if name in ("exact", "numeric_last"):
        from nanochat.fixed_eval import score_completion
        return float(score_completion(name, reference, response))
    verifier = VERIFIERS[name]
    if not response.strip() or len(response) > 32768:
        return 0.
    try:
        if name in ("process", "algebra_process", "zh_rubric"):
            return verifier.progress(response, environment)
        return float(verifier.verify(prompt, response, reference, environment))
    except (ArithmeticError, ValueError, TypeError, LookupError, SyntaxError, RecursionError, subprocess.TimeoutExpired):
        return 0.


def validate(name, prompt, reference, env):
    if name not in NAMES or not isinstance(env, dict):
        raise ValueError("Expected supported verifier and object environment")
    if name == "json" and "schema" in env:
        schema_validator(json.dumps(env["schema"]))
    if name == "process" and not all(isinstance(step,list) and step for step in env["steps"]):
        raise ValueError("Each step needs a list of accepted answers")
    if name not in ("exact", "numeric_last") and score(name, prompt, reference, reference, env) != 1:
        raise ValueError(f"Reference fails {name} verification")


def suspicious(text, max_repeat):
    if not max_repeat:
        return False
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    return (any(c in text for c in ("<|assistant_end|>", "<|assistant_start|>"))
            or max(Counter(lines).values(), default=0) > max_repeat
            or any(c in text for c in ("\u200b", "\u202e", "\x00")))
