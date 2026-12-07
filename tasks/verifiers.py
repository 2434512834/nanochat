"""Small, composable verifier contracts for reasoning training and evaluation.

Verifiers are deliberately external to the model. A verifier result is
evidence for a reward, never a claim that the generated chain is a faithful
readout of hidden state.
"""

import ast
import math
import operator
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Protocol
from urllib.parse import urlparse

import regex as timeout_regex

from nanochat.fingerprints import strict_json_loads
from nanochat.protocol.text_operations import copy_span

STRICT_TEXT_VERIFIERS = frozenset({"exact_text", "exact_bytes", "span_copy", "poetry_exact"})


@dataclass(frozen=True)
class VerificationResult:
    correct: bool
    verifier: str
    score: float = 1.0
    issues: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.correct, bool):
            raise TypeError("correct must be bool")
        if not isinstance(self.verifier, str) or not self.verifier.strip():
            raise ValueError("verifier must be non-empty")
        if not math.isfinite(float(self.score)) or not 0.0 <= float(self.score) <= 1.0:
            raise ValueError("score must be in [0, 1]")


class Verifier(Protocol):
    name: str

    def verify(
        self, problem: str, answer: str, *, context: Mapping[str, Any] | None = None
    ) -> VerificationResult: ...


class ExactMatchVerifier:
    name = "exact_match"

    def verify(self, problem, answer, *, context=None):
        expected = (context or {}).get("expected")
        if expected is None:
            return VerificationResult(False, self.name, 0.0, ("missing expected value",))
        ok = str(answer).strip() == str(expected).strip()
        return VerificationResult(
            ok, self.name, 1.0 if ok else 0.0, evidence={"expected": expected}
        )


class ExactTextVerifier:
    def __init__(self, name):
        self.name = name

    def verify(self, problem, answer, *, context=None):
        expected = (context or {}).get("expected")
        matches = isinstance(answer, str) and isinstance(expected, str) and answer == expected
        return VerificationResult(matches, self.name, float(matches))


_ANS_RE = re.compile(r"(?:^|\b)ANS\s*=\s*(?P<answer>[^\n\r<]+)", re.IGNORECASE)
_LATEX_FRAC_RE = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")


def extract_math_answer(text):
    if not isinstance(text, str):
        return ""
    boxed = _extract_boxed_answers(text)
    if boxed:
        return boxed[-1].strip()
    ans = _ANS_RE.findall(text)
    if ans:
        return ans[-1].strip()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


def _extract_boxed_answers(text):
    answers = []
    marker = "\\boxed"
    offset = 0
    while True:
        start = text.find(marker, offset)
        if start < 0:
            return answers
        brace = text.find("{", start + len(marker))
        if brace < 0:
            offset = start + len(marker)
            continue
        depth = 0
        for index in range(brace, len(text)):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    answers.append(text[brace + 1 : index])
                    offset = index + 1
                    break
        else:
            return answers


def _normalize_math_text(value):
    value = str(value).strip()
    value = value.removeprefix("$").removesuffix("$").strip()
    value = _LATEX_FRAC_RE.sub(r"(\1)/(\2)", value)
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\cdot", "*").replace("\\times", "*")
    value = value.replace("^", "**")
    return value.replace(",", "").strip()


_ARITHMETIC_TEXT = re.compile(r"[0-9eE.+*/() \t-]{1,256}")
_DECIMAL_EXPONENT = re.compile(r"[eE]([+-]?[0-9]+)")
_ARITHMETIC_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_MAX_ARITHMETIC_BITS = 4096


def _bounded_fraction(value):
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_ARITHMETIC_BITS:
        raise ValueError("arithmetic value exceeds the verifier limit")
    return value


def _evaluate_arithmetic(node, source):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _bounded_fraction(Fraction(ast.get_source_segment(source, node)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        number = _evaluate_arithmetic(node.operand, source)
        return -number if isinstance(node.op, ast.USub) else number
    if not isinstance(node, ast.BinOp):
        raise ValueError("unsupported arithmetic expression")
    operation = type(node.op)
    if operation not in _ARITHMETIC_OPERATORS and operation is not ast.Pow:
        raise ValueError("unsupported arithmetic operator")
    left = _evaluate_arithmetic(node.left, source)
    right = _evaluate_arithmetic(node.right, source)
    if operation is ast.Pow:
        if right.denominator != 1 or abs(right.numerator) > 64:
            raise ValueError("arithmetic power must be a bounded integer")
        if max(left.numerator.bit_length(), left.denominator.bit_length()) * abs(right) > _MAX_ARITHMETIC_BITS:
            raise ValueError("arithmetic power exceeds the verifier limit")
        return _bounded_fraction(left ** right.numerator)
    return _bounded_fraction(_ARITHMETIC_OPERATORS[operation](left, right))


def _parse_fraction(value):
    value = _normalize_math_text(value)
    if not _ARITHMETIC_TEXT.fullmatch(value) or any(
        abs(int(exponent)) > 1000 for exponent in _DECIMAL_EXPONENT.findall(value)
    ):
        return None
    try:
        return _bounded_fraction(Fraction(value))
    except (ValueError, ZeroDivisionError):
        try:
            return _evaluate_arithmetic(ast.parse(value, mode="eval").body, value)
        except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
            return None


class MathAnswerVerifier:
    """Verify final math answers with ANS= extraction and numeric equivalence."""

    name = "math_answer"

    def __init__(self, expected, *, tolerance=0.0, symbolic_backend="off"):
        if expected is None:
            raise ValueError("math_answer verifier requires expected")
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise ValueError("math_answer tolerance must be numeric")
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("math_answer tolerance must be finite and non-negative")
        if symbolic_backend != "off":
            raise ValueError(
                "math_answer symbolic_backend must be 'off'; symbolic parsing "
                "of untrusted model output is disabled"
            )
        self.expected = str(expected)
        self.tolerance = tolerance
        self.symbolic_backend = symbolic_backend

    def verify(self, problem, answer, *, context=None):
        del problem, context
        candidate = extract_math_answer(answer)
        expected_text = _normalize_math_text(self.expected)
        candidate_text = _normalize_math_text(candidate)
        expected_fraction = _parse_fraction(expected_text)
        candidate_fraction = _parse_fraction(candidate_text)
        if expected_fraction is not None and candidate_fraction is not None:
            exact_diff = abs(candidate_fraction - expected_fraction)
            correct = exact_diff <= Fraction(str(self.tolerance))
            try:
                diff = float(exact_diff)
            except OverflowError:
                diff = None
            return VerificationResult(
                correct,
                self.name,
                1.0 if correct else 0.0,
                ()
                if correct
                else (f"numeric mismatch: expected {expected_text}, got {candidate_text}",),
                {
                    "expected": expected_text,
                    "candidate": candidate_text,
                    "difference": diff,
                    "tolerance": self.tolerance,
                },
            )
        correct = candidate_text == expected_text
        return VerificationResult(
            correct,
            self.name,
            1.0 if correct else 0.0,
            () if correct else (f"text mismatch: expected {expected_text}, got {candidate_text}",),
            {
                "expected": expected_text,
                "candidate": candidate_text,
                "symbolic_backend": self.symbolic_backend,
            },
        )


class JsonObjectVerifier:
    """Minimal dependency-free JSON object/schema verifier."""

    name = "json_object"

    def __init__(self, required: Mapping[str, type] | None = None):
        self.required = dict(required or {})

    def verify(self, problem, answer, *, context=None):
        try:
            value = strict_json_loads(
                answer,
                source="json_object verifier answer",
            )
            if not isinstance(value, dict):
                raise ValueError("JSON result is not an object")
            for key, expected_type in self.required.items():
                if key not in value:
                    raise ValueError(f"missing key: {key}")
                # In Python, bool subclasses int. JSON schema semantics do not:
                # an argument declared as integer must reject true/false.
                expected_types = (
                    expected_type if isinstance(expected_type, tuple) else (expected_type,)
                )
                if isinstance(value[key], bool) and bool not in expected_types:
                    raise ValueError(f"key {key} has wrong type")
                if not isinstance(value[key], expected_type):
                    raise ValueError(f"key {key} has wrong type")
            return VerificationResult(True, self.name, 1.0, evidence={"keys": sorted(value)})
        except (ValueError, TypeError) as exc:
            return VerificationResult(False, self.name, 0.0, (str(exc),))


class RegexRuleVerifier:
    name = "regex_rule"
    _timeout_seconds = 0.05
    _max_answer_chars = 100_000

    def __init__(self, pattern: str, flags: int = 0):
        if len(pattern) > 4096:
            raise ValueError("regex pattern must be at most 4096 characters")
        self.pattern = timeout_regex.compile(pattern, flags)

    def verify(self, problem, answer, *, context=None):
        del problem, context
        if not isinstance(answer, str):
            return VerificationResult(False, self.name, 0.0, ("answer must be text",))
        if len(answer) > self._max_answer_chars:
            return VerificationResult(
                False, self.name, 0.0, ("answer exceeds regex verification limit",)
            )
        try:
            ok = bool(self.pattern.search(answer, timeout=self._timeout_seconds))
        except TimeoutError:
            return VerificationResult(False, self.name, 0.0, ("regex verification timed out",))
        return VerificationResult(ok, self.name, 1.0 if ok else 0.0)


class ContainsVerifier:
    """Check required/forbidden substrings without executable rules."""

    name = "contains"

    def __init__(self, required=(), forbidden=(), *, case_insensitive=True):
        for label, values in (("required", required), ("forbidden", forbidden)):
            if not isinstance(values, (list, tuple)) or not all(
                isinstance(value, str) for value in values
            ):
                raise ValueError(f"{label} must be a string list")
        self.required = tuple(required)
        self.forbidden = tuple(forbidden)
        self.case_insensitive = bool(case_insensitive)

    def verify(self, problem, answer, *, context=None):
        del problem, context
        if not isinstance(answer, str):
            return VerificationResult(False, self.name, 0.0, ("answer must be text",))
        haystack = answer.casefold() if self.case_insensitive else answer
        normalize = str.casefold if self.case_insensitive else (lambda value: value)
        missing = [value for value in self.required if normalize(value) not in haystack]
        present = [value for value in self.forbidden if normalize(value) in haystack]
        correct = not missing and not present
        issues = tuple(
            [f"missing required text: {value}" for value in missing]
            + [f"forbidden text present: {value}" for value in present]
        )
        return VerificationResult(
            correct,
            self.name,
            1.0 if correct else 0.0,
            issues,
            {"missing": missing, "forbidden": present},
        )


class CitationVerifier:
    """Validate citation domains and required evidence text.

    This is a deterministic consistency check, not proof that the cited page
    actually supports the answer. Dataset construction must still bind
    ``required_text`` to trusted source material.
    """

    name = "citation"
    _url = re.compile(r"https?://[^\s\]>)\"']+")

    def __init__(self, allowed_domains, *, min_urls=1, required_text=()):
        if not isinstance(allowed_domains, (list, tuple)) or not allowed_domains:
            raise ValueError("citation verifier needs non-empty allowed_domains")
        if not all(isinstance(domain, str) and domain.strip() for domain in allowed_domains):
            raise ValueError("citation allowed_domains must contain non-empty strings")
        if isinstance(min_urls, bool) or not isinstance(min_urls, int) or min_urls < 1:
            raise ValueError("citation min_urls must be a positive integer")
        if not isinstance(required_text, (list, tuple)) or not all(
            isinstance(value, str) for value in required_text
        ):
            raise ValueError("citation required_text must be a string list")
        self.allowed_domains = tuple(domain.casefold().lstrip(".") for domain in allowed_domains)
        self.min_urls = min_urls
        self.required_text = tuple(required_text)

    def verify(self, problem, answer, *, context=None):
        del problem, context
        if not isinstance(answer, str):
            return VerificationResult(False, self.name, 0.0, ("answer must be text",))
        allowed_urls = []
        rejected_urls = []
        for url in self._url.findall(answer):
            host = (urlparse(url).hostname or "").casefold()
            if any(
                host == domain or host.endswith("." + domain) for domain in self.allowed_domains
            ):
                allowed_urls.append(url)
            else:
                rejected_urls.append(url)
        missing_text = [
            value for value in self.required_text if value.casefold() not in answer.casefold()
        ]
        correct = len(allowed_urls) >= self.min_urls and not rejected_urls and not missing_text
        issues = []
        if len(allowed_urls) < self.min_urls:
            issues.append(f"expected at least {self.min_urls} citation URL(s) from allowed domains")
        issues.extend(f"citation URL is outside allowed domains: {url}" for url in rejected_urls)
        issues.extend(f"missing evidence text: {value}" for value in missing_text)
        return VerificationResult(
            correct,
            self.name,
            1.0 if correct else 0.0,
            tuple(issues),
            {
                "allowed_urls": allowed_urls,
                "rejected_urls": rejected_urls,
                "missing_text": missing_text,
            },
        )


class StateMachineVerifier:
    """Execute a declarative action plan against trusted state transitions.

    Answers must be JSON: either ``["action", ...]`` or
    ``{"actions": ["action", ...]}``. No model-supplied code is executed.
    """

    name = "state_machine"

    def __init__(self, initial_state, transitions, *, accepting_states=()):
        if not isinstance(initial_state, str) or not initial_state.strip():
            raise ValueError("state_machine initial_state must be non-empty text")
        if not isinstance(transitions, list) or not transitions:
            raise ValueError("state_machine transitions must be a non-empty list")
        transition_map = {}
        states = {initial_state}
        for index, transition in enumerate(transitions):
            if not isinstance(transition, Mapping):
                raise ValueError(f"state_machine transitions[{index}] must be an object")
            source = transition.get("from")
            action = transition.get("action")
            target = transition.get("to")
            if not all(
                isinstance(value, str) and value.strip() for value in (source, action, target)
            ):
                raise ValueError(
                    f"state_machine transitions[{index}] needs non-empty from/action/to"
                )
            key = (source, action)
            if key in transition_map:
                raise ValueError(
                    f"state_machine has duplicate transition for state={source!r}, action={action!r}"
                )
            transition_map[key] = target
            states.update((source, target))
        if not isinstance(accepting_states, (list, tuple)) or not all(
            isinstance(state, str) and state.strip() for state in accepting_states
        ):
            raise ValueError("state_machine accepting_states must be a string list")
        unknown = sorted(set(accepting_states) - states)
        if unknown:
            raise ValueError(f"state_machine accepting_states are unknown: {unknown}")
        self.initial_state = initial_state
        self.transitions = transition_map
        self.accepting_states = frozenset(accepting_states)

    def verify(self, problem, answer, *, context=None):
        del problem, context
        try:
            payload = strict_json_loads(
                answer,
                source="state_machine verifier answer",
            )
            actions = payload.get("actions") if isinstance(payload, dict) else payload
            if not isinstance(actions, list) or not actions:
                raise ValueError("state_machine answer needs a non-empty actions array")
            if not all(isinstance(action, str) and action.strip() for action in actions):
                raise ValueError("state_machine actions must be non-empty strings")
        except (TypeError, ValueError) as exc:
            return VerificationResult(False, self.name, 0.0, (str(exc),))

        state = self.initial_state
        visited = [state]
        for index, action in enumerate(actions):
            next_state = self.transitions.get((state, action))
            if next_state is None:
                return VerificationResult(
                    False,
                    self.name,
                    0.0,
                    (f"step {index + 1}: action {action!r} is invalid in state {state!r}",),
                    {
                        "failed_step": index + 1,
                        "state": state,
                        "action": action,
                        "visited": visited,
                    },
                )
            state = next_state
            visited.append(state)
        if self.accepting_states and state not in self.accepting_states:
            return VerificationResult(
                False,
                self.name,
                0.0,
                (f"final state {state!r} is not accepting",),
                {"final_state": state, "visited": visited},
            )
        return VerificationResult(
            True,
            self.name,
            1.0,
            evidence={"final_state": state, "visited": visited},
        )


@dataclass(frozen=True)
class VerifierBinding:
    verifier: Verifier
    context: Mapping[str, Any] = field(default_factory=dict)
    name: str = "verifier"

    def verify(self, problem, answer):
        return self.verifier.verify(problem, answer, context=self.context)


class VerifierRegistry:
    """Registry of declarative verifier factories shared by training and serving."""

    def __init__(self):
        self._factories = {}
        self._online_safe = set()

    def register(self, kind, factory, *, online_safe=False):
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("verifier kind must be non-empty text")
        if not callable(factory):
            raise TypeError("verifier factory must be callable")
        if kind in self._factories:
            raise ValueError(f"verifier kind already registered: {kind}")
        self._factories[kind] = factory
        if online_safe:
            self._online_safe.add(kind)
        return self

    @property
    def kinds(self):
        return tuple(sorted(self._factories))

    @property
    def online_safe_kinds(self):
        return tuple(sorted(self._online_safe))

    def build(self, spec, *, online_safe_only=False):
        if spec is None:
            return None
        if not isinstance(spec, Mapping):
            raise ValueError("verifier must be an object")
        kind = spec.get("type", "none")
        if kind == "none":
            return None
        factory = self._factories.get(kind)
        if factory is None:
            raise ValueError(f"unknown verifier type: {kind!r}; available: {', '.join(self.kinds)}")
        if online_safe_only and kind not in self._online_safe:
            allowed = ", ".join(("none", *self.online_safe_kinds))
            raise ValueError(f"online verifier type must be {allowed}")
        binding = factory(dict(spec))
        if not isinstance(binding, VerifierBinding):
            raise TypeError(f"verifier factory {kind!r} did not return VerifierBinding")
        return binding


_TYPE_NAMES = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
}


def _exact_binding(spec):
    if "expected" not in spec:
        raise ValueError("exact verifier requires expected")
    expected = spec["expected"]
    if isinstance(expected, (dict, list)):
        raise ValueError("exact expected must be a scalar")
    return VerifierBinding(ExactMatchVerifier(), {"expected": expected}, "exact_match")


def _strict_text_binding(spec):
    kind = spec["type"]
    if kind == "span_copy":
        expected = copy_span(spec.get("source"), spec.get("start"), spec.get("end"))
    elif kind == "exact_bytes":
        encoded = spec.get("expected_utf8_hex")
        if not isinstance(encoded, str):
            raise ValueError("exact_bytes requires expected_utf8_hex")
        try:
            expected = bytes.fromhex(encoded).decode("utf-8", errors="strict")
        except ValueError as exc:
            raise ValueError("expected_utf8_hex must encode valid UTF-8") from exc
    else:
        expected = spec.get("expected")
    if not isinstance(expected, str):
        raise ValueError(f"{kind} requires string expected text")
    expected.encode("utf-8", errors="strict")
    return VerifierBinding(ExactTextVerifier(kind), {"expected": expected}, kind)


def _math_answer_binding(spec):
    return VerifierBinding(
        MathAnswerVerifier(
            spec.get("expected"),
            tolerance=spec.get("tolerance", 0.0),
            symbolic_backend=spec.get("symbolic_backend", "off"),
        ),
        {},
        "math_answer",
    )


def _json_binding(spec):
    required = spec.get("required", {})
    if not isinstance(required, Mapping):
        raise ValueError("json_object required must be an object")
    resolved = {}
    for key, type_name in required.items():
        if not isinstance(key, str) or not key:
            raise ValueError("json_object keys must be non-empty strings")
        if type_name not in _TYPE_NAMES:
            raise ValueError(f"unsupported JSON type name: {type_name}")
        resolved[key] = _TYPE_NAMES[type_name]
    return VerifierBinding(JsonObjectVerifier(resolved), {}, "json_object")


def _regex_binding(spec):
    pattern = spec.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("regex verifier needs a non-empty pattern")
    flags = re.IGNORECASE if spec.get("case_insensitive") else 0
    try:
        verifier = RegexRuleVerifier(pattern, flags=flags)
    except (timeout_regex.error, ValueError) as exc:
        raise ValueError(f"invalid regex pattern: {exc}") from exc
    return VerifierBinding(verifier, {}, "regex_rule")


def _contains_binding(spec):
    verifier = ContainsVerifier(
        spec.get("contains", []),
        spec.get("forbidden", []),
        case_insensitive=spec.get("case_insensitive", True),
    )
    return VerifierBinding(verifier, {}, verifier.name)


def _citation_binding(spec):
    verifier = CitationVerifier(
        spec.get("allowed_domains"),
        min_urls=spec.get("min_urls", 1),
        required_text=spec.get("required_text", []),
    )
    return VerifierBinding(verifier, {}, verifier.name)


def _state_machine_binding(spec):
    verifier = StateMachineVerifier(
        spec.get("initial_state"),
        spec.get("transitions"),
        accepting_states=spec.get("accepting_states", []),
    )
    return VerifierBinding(verifier, {}, verifier.name)


DEFAULT_VERIFIER_REGISTRY = VerifierRegistry()
DEFAULT_VERIFIER_REGISTRY.register("exact", _exact_binding, online_safe=True)
for _kind in sorted(STRICT_TEXT_VERIFIERS):
    DEFAULT_VERIFIER_REGISTRY.register(_kind, _strict_text_binding, online_safe=True)
DEFAULT_VERIFIER_REGISTRY.register("math_answer", _math_answer_binding, online_safe=True)
DEFAULT_VERIFIER_REGISTRY.register("json_object", _json_binding, online_safe=True)
DEFAULT_VERIFIER_REGISTRY.register("contains", _contains_binding, online_safe=True)
DEFAULT_VERIFIER_REGISTRY.register("citation", _citation_binding, online_safe=True)
DEFAULT_VERIFIER_REGISTRY.register("state_machine", _state_machine_binding, online_safe=True)
DEFAULT_VERIFIER_REGISTRY.register("regex", _regex_binding, online_safe=False)
