import pytest

from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY


@pytest.mark.parametrize(
    "spec, correct, incorrect",
    [
        ({"type": "exact", "expected": "four"}, "four", "five"),
        ({"type": "math_answer", "expected": "1/2"}, r"\boxed{\frac{1}{2}}", "ANS=1/0"),
        ({"type": "json_object", "required": {"count": "int"}}, '{"count": 1}', '{"count": true}'),
        ({"type": "regex", "pattern": r"^item-[0-9]+$"}, "item-12", "wrong-item-12"),
        ({"type": "contains", "contains": ["yes"], "forbidden": ["maybe"]}, "YES", "yes, maybe"),
        (
            {"type": "citation", "allowed_domains": ["example.com"]},
            "https://docs.example.com/page",
            "https://example.com.invalid/page",
        ),
        (
            {
                "type": "state_machine",
                "initial_state": "start",
                "transitions": [{"from": "start", "action": "finish", "to": "done"}],
                "accepting_states": ["done"],
            },
            '["finish"]',
            '["finish", "finish"]',
        ),
    ],
)
def test_registered_verifiers_distinguish_pass_from_failure(spec, correct, incorrect):
    binding = DEFAULT_VERIFIER_REGISTRY.build(spec)
    accepted = binding.verify("question", correct)
    rejected = binding.verify("question", incorrect)
    assert (accepted.correct, accepted.score) == (True, 1.0)
    assert (rejected.correct, rejected.score) == (False, 0.0)


@pytest.mark.parametrize("spec", [
    False,
    {"type": "unknown"},
    {"type": "math_answer", "expected": "1", "tolerance": -1},
    {"type": "math_answer", "expected": "1", "symbolic_backend": "on"},
    {"type": "json_object", "required": {"count": "unknown"}},
    {"type": "regex", "pattern": "["},
])
def test_registry_rejects_invalid_rules(spec):
    with pytest.raises(ValueError):
        DEFAULT_VERIFIER_REGISTRY.build(spec)


def test_registry_enforces_online_safe_rules():
    assert DEFAULT_VERIFIER_REGISTRY.build({"type": "none"}) is None
    with pytest.raises(ValueError, match="online verifier type"):
        DEFAULT_VERIFIER_REGISTRY.build(
            {"type": "regex", "pattern": "hello"}, online_safe_only=True
        )


@pytest.mark.parametrize("candidate, expected", [
    ("1+2*3", "7"), ("2^3", "8"), ("(1+2)*3", "9"), ("0.1 + 0.2", "3/10"),
    ("-2^2", "-4"), ("(1/2)^-2", "4"), ("1.2e-3 + 0.0018", "0.003"), ("1,000 + 2", "1002"),
])
def test_math_answer_compares_bounded_arithmetic(candidate, expected):
    binding = DEFAULT_VERIFIER_REGISTRY.build({"type": "math_answer", "expected": expected})
    assert binding.verify("Compute", candidate).correct


@pytest.mark.parametrize("candidate", ["1/0", "9**1000000000", "1e99999999", "sqrt(4)", "2//1", "2^0.5", "0,2"])
def test_math_answer_rejects_unsupported_or_unbounded_arithmetic(candidate):
    binding = DEFAULT_VERIFIER_REGISTRY.build({"type": "math_answer", "expected": "2"})
    assert not binding.verify("Compute", candidate).correct
