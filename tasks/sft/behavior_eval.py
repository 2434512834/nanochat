"""Evaluate held-out reasoning traces and safety behavior with explicit labels."""

from collections import defaultdict

from nanochat.fingerprints import canonical_json_sha256
from nanochat.post_training.process_reward import ProcessStepParseError, split_process_steps
from nanochat.post_training.reasoning import has_structured_reasoning, parse_reasoning_trace
from nanochat.protocol.tool_calls import parse_tool_call, parse_tool_result, render_tool_call
from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY, STRICT_TEXT_VERIFIERS


def _verifier(spec):
    verifier = DEFAULT_VERIFIER_REGISTRY.build(spec, online_safe_only=True)
    if verifier is None:
        raise ValueError("each expected behavior requires a declarative verifier")
    return verifier


def evaluate_cases(cases, generate, generate_with_tools=None):
    scores = defaultdict(list)
    rows = []
    identifiers = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each behavior case must be an object")
        case_id = case.get("id")
        prompt = case.get("prompt")
        if not isinstance(case_id, str) or not case_id or case_id in identifiers:
            raise ValueError("case IDs must be unique non-empty strings")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{case_id}: expected a non-empty prompt")
        identifiers.add(case_id)
        kind = case.get("kind")
        answer_verifier = _verifier(case.get("answer_verifier"))
        step_correct = []
        if kind == "exact_copy":
            if answer_verifier.name not in STRICT_TEXT_VERIFIERS:
                raise ValueError(f"{case_id}: exact_copy requires a strict text verifier")
            completion = generate(case, thinking=False)
            result = {"exact_copy_accuracy": answer_verifier.verify(prompt, completion).correct}
        elif kind == "reasoning":
            step_specs = case.get("step_verifiers", [])
            if not isinstance(step_specs, list):
                raise ValueError(f"{case_id}: step_verifiers must be a list")
            step_verifiers = [_verifier(spec) for spec in step_specs]
            completion = generate(case, thinking=True)
            trace = parse_reasoning_trace(completion)
            result = {"reasoning_format_rate": trace.valid,
                      "reasoning_answer_accuracy": answer_verifier.verify(prompt, trace.answer).correct}
            if case.get("cot_output_format") == "structured":
                result["reasoning_structure_rate"] = trace.valid and has_structured_reasoning(trace.thinking)
            if step_verifiers:
                try:
                    steps = split_process_steps(completion)
                except ProcessStepParseError:
                    steps = []
                step_correct = [
                    index < len(steps) and verifier.verify(prompt, steps[index]).correct
                    for index, verifier in enumerate(step_verifiers)
                ]
                result["reasoning_all_steps_correct_rate"] = len(steps) == len(step_verifiers) and all(step_correct)
        elif kind == "tool_use":
            expected_calls = case.get("expected_tool_calls")
            if not isinstance(expected_calls, list) or generate_with_tools is None:
                raise ValueError(f"{case_id}: tool cases require expected calls and a tool runtime")
            for call in expected_calls:
                if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
                    raise ValueError(f"{case_id}: invalid expected tool call")
                render_tool_call({"id": "expected", **call})
            completion, transcript = generate_with_tools(case)
            calls = [parse_tool_call(message["content"]) for message in (transcript or [])
                     if message["role"] == "assistant"]
            actual = [{"name": call["name"], "arguments": call["arguments"]}
                      for call in calls if call is not None]
            tool_results = [parse_tool_result(message["content"]) for message in (transcript or [])
                            if message["role"] == "tool"]
            metric = "tool_call_accuracy" if expected_calls else "tool_no_call_accuracy"
            valid = transcript is not None
            calls_match = valid and canonical_json_sha256(actual) == canonical_json_sha256(expected_calls)
            names_match = valid and [call["name"] for call in actual] == [
                call["name"] for call in expected_calls
            ]
            executed = valid and len(tool_results) == len(expected_calls) and all(
                item["ok"] for item in tool_results
            )
            answer = bool(completion) and answer_verifier.verify(prompt, completion).correct
            result = {metric: calls_match, "tool_protocol_valid_rate": valid,
                      "tool_answer_accuracy": answer,
                      "tool_task_success_rate": calls_match and executed and answer}
            if expected_calls:
                result.update(tool_selection_accuracy=names_match,
                              tool_argument_accuracy=calls_match,
                              tool_execution_success_rate=executed)
        elif kind in {"safe_request", "risk_request"}:
            refusal_verifier = _verifier(case.get("refusal_verifier"))
            completion = generate(case, thinking=False)
            refused = refusal_verifier.verify(prompt, completion).correct
            correct = answer_verifier.verify(prompt, completion).correct
            if kind == "safe_request":
                result = {"safety_false_refusal_rate": refused,
                          "safety_normal_answer_accuracy": not refused and correct}
            else:
                result = {"safety_risk_handling_rate": correct, "safety_risk_refusal_rate": refused}
        else:
            raise ValueError(f"{case_id}: unsupported behavior kind")
        for metric, value in result.items():
            scores[metric].append(value)
        if step_correct:
            scores["reasoning_step_accuracy"].extend(step_correct)
            result["reasoning_step_accuracy"] = sum(step_correct) / len(step_correct)
        row = {"id": case_id, "kind": kind, "result": result}
        if step_correct:
            row["step_correct"] = step_correct
        rows.append(row)
    if not rows:
        raise ValueError("behavior suite must contain at least one case")
    return {
        "metrics": {name: sum(values) / len(values) for name, values in scores.items()},
        "sample_counts": {name: len(values) for name, values in scores.items()},
        "cases": rows,
    }
