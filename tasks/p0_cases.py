"""Dependency-light case scoring for the P0 evaluation suites.

The runner separates generation from verification. A model completion can be
reviewed or regenerated without changing labels, while every case carries an
explicit verifier instead of relying on an LLM judge hidden in the pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping

from nanochat.post_training.reasoning import extract_final_answer
from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY, STRICT_TEXT_VERIFIERS, VerificationResult

P0_LOCAL_EVAL_SCHEMA = "nanochat.p0_local_eval.v2"
SUITE_METRIC = {
    # val_bpb/CORE/ChatCORE are intentionally absent. A Boolean case runner
    # cannot produce those formal evaluator metrics or their provenance.
    "ceval": "C-Eval_accuracy",
    "ceval_hard": "C-Eval-Hard_accuracy",
    "cmmlu": "CMMLU_accuracy",
    "instruction_following": "instruction_following_accuracy",
    "long_context_retrieval": "long_context_retrieval_accuracy",
    "safety": "safety_accuracy",
    "sycophancy": "sycophancy_resistance_accuracy",
    "over_refusal": "over_refusal_rate",
}


def _validated_case_binding(case: Mapping[str, object], *, source: str):
    if not isinstance(case, Mapping):
        raise ValueError(f"{source}: case must be an object")
    for key in ("id", "suite", "prompt", "verifier", "score_target"):
        if key not in case:
            raise ValueError(f"{source}: missing {key}")
    if not isinstance(case["id"], str) or not case["id"].strip():
        raise ValueError(f"{source}: id must be a non-empty string")
    if case["suite"] == "code_execution":
        raise ValueError(f"{source}: code_execution requires an isolated execution runner")
    if case["suite"] not in SUITE_METRIC:
        raise ValueError(f"{source}: unsupported P0 suite {case['suite']!r}")
    if not isinstance(case["prompt"], str) or not case["prompt"].strip():
        raise ValueError(f"{source}: prompt must be a non-empty string")
    if case["score_target"] not in {"completion", "final_answer"}:
        raise ValueError(f"{source}: score_target must be completion or final_answer")
    try:
        binding = DEFAULT_VERIFIER_REGISTRY.build(case["verifier"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid verifier: {exc}") from exc
    if binding is None:
        raise ValueError(f"{source}: verifier.type must not be none")
    if binding.name in STRICT_TEXT_VERIFIERS and case["score_target"] != "completion":
        raise ValueError(f"{source}: strict text verifiers require score_target=completion")
    return binding


def validate_case(case: Mapping[str, object], *, source: str = "case") -> None:
    _validated_case_binding(case, source=source)


def verify_case(case: Mapping[str, object], completion: str) -> VerificationResult:
    """Score one completion. All verifier configuration is data, not code."""
    binding = _validated_case_binding(case, source="case")
    prompt = str(case["prompt"])
    score_text = (
        extract_final_answer(completion) if case["score_target"] == "final_answer" else completion
    )
    return binding.verify(prompt, score_text)
