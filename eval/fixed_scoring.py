"""Reproducible, locally supplied generative evaluation suites.

The suite is intentionally external to the codebase. It records the exact
prompt and answer for every item; this module pins its bytes, checks declared
unseen items against known training hashes, and reports item-level outcomes.
"""

from __future__ import annotations

import hashlib
import io
import json
from nanochat.validation import unique_keys
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow.parquet as pq

from data.parquet.quality import FULL_SCAN_METHOD, sha256_file
from eval.eval_buckets import DEFAULT_LENGTH_EDGES_BYTES, length_bucket
from eval.numeric_answers import gsm8k_final_answer, gsm8k_reference, last_decimal, numeric_reference
from nanochat.assistant_response import AssistantResponseParser


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
# Chinese text can touch a number. Never restart after a sign when the
# signed number itself was excluded (e.g. the exponent in "1e-2").
_LEGACY_NUMBER = re.compile(
    r"(?<![A-Za-z_\d.+-])([-+]?(?:\d+(?:\.\d*)?|\.\d+))([eE][+-]?\d+)?(?![A-Za-z_\d.+-])"
)
NUMERIC_LAST_RULE = "numeric_last_v3"
GSM8K_FINAL_RULE = "gsm8k_final_v1"
GSM8K_FINAL_METRIC = "gsm8k_final"
from nanochat.rewards import VERIFIERS, validate as validate_reward
_METRICS = {"exact", "numeric_last", GSM8K_FINAL_METRIC, *VERIFIERS}
_SLICES = {"fixed", "unseen"}
SCORING_RULES_VERSION = 4
SCORING_RULES = {
    "legacy_exact_v1", "literal_v2",
    "nfc_trim_v2", "zh_short_v2", "decimal_literal_v2", "json_object_v1", "numeric_last_v2",
}
_LEGACY_RULES = {"exact": "legacy_exact_v1", "numeric_last": NUMERIC_LAST_RULE,
                 GSM8K_FINAL_METRIC: GSM8K_FINAL_RULE}
_LEGACY_RULES.update({name: f"reward_{name}_v2" if name in ("conversation", "fact") else f"reward_{name}_v1"
                      for name in VERIFIERS})
SCORING_RULES.update(_LEGACY_RULES.values())
_DECIMAL_LITERAL = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z")
_NUMERIC_TRANSLATION = str.maketrans({
    **{ord(chr(0xFF10 + digit)): str(digit) for digit in range(10)},
    ord("＋"): "+", ord("－"): "-", ord("−"): "-", ord("．"): ".",
})
_ZH_TERMINAL_PUNCTUATION = "。！？!?"
_REGRESSION_KEYS = {"min_visible_tokens", "max_repeated_3gram_ratio", "allow_length_stop"}


def _regression_thresholds(case: dict, *, line_number=None) -> dict:
    supplied = case.get("regression_thresholds", {})
    prefix = f"Suite line {line_number}: " if line_number is not None else ""
    if not isinstance(supplied, dict) or set(supplied) - _REGRESSION_KEYS:
        raise ValueError(prefix + "invalid regression_thresholds keys")
    values = {"min_visible_tokens": 1, "max_repeated_3gram_ratio": 0.25,
              "allow_length_stop": False, **supplied}
    if type(values["min_visible_tokens"]) is not int or values["min_visible_tokens"] < 0:
        raise ValueError(prefix + "min_visible_tokens must be nonnegative")
    ratio = values["max_repeated_3gram_ratio"]
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError(prefix + "max_repeated_3gram_ratio must be between 0 and 1")
    if type(values["allow_length_stop"]) is not bool:
        raise ValueError(prefix + "allow_length_stop must be bool")
    return values


def _repeated_ngram_ratio(tokens: Sequence[int], n: int = 3) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    return (len(grams) - len(set(grams))) / len(grams)


def collect_generation(engine, prompt: list[int], tokenizer, *, max_tokens: int,
                       enable_tools: bool, temperature: float = 0.0,
                       top_k: int | None = None, seed: int = 42) -> dict:
    """Keep the Engine's real terminal event and model/tool token provenance."""
    parser = AssistantResponseParser(tokenizer, enable_tools=enable_tools)
    for step in engine.generate_steps(
        prompt, num_samples=1, max_tokens=max_tokens, temperature=temperature,
        top_k=top_k, seed=seed, enable_tools=enable_tools,
    ):
        parser.feed(step)
    parser.close()
    response = parser.response
    statuses = Counter(event.status for event in response.tool_results)
    sampled_tokens = sum(response.sample_masks)
    generated_tokens = len(response.raw_token_ids)
    return {
        "completion": response.content, "assistant_content": response.content,
        "raw_completion": response.completion,
        "history_token_ids": list(response.history_token_ids),
        "finish_reason": response.finish_reason,
        "generated_tokens": generated_tokens, "visible_output_tokens": len(response.content_token_ids),
        "sampled_tokens": sampled_tokens, "tool_tokens": generated_tokens - sampled_tokens,
        "tool_call_count": len(response.tool_calls),
        "tool_success_count": statuses["success"],
        "tool_failure_count": len(response.tool_calls) - statuses["success"],
        "tool_incomplete_count": statuses["incomplete"],
        "tool_budget_exceeded_count": statuses["budget_exceeded"],
        "terminal_token_id": response.terminal_token_id,
        "repeated_3gram_ratio": _repeated_ngram_ratio(response.content_token_ids),
        "replacement_character_count": response.content.count("\ufffd"),
        "token_provenance": [asdict(event) for event in response.provenance],
        "tool_events": [asdict(event) for event in response.tool_results],
    }


def _valid_sha256(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _validate_messages(messages, line_number):
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Suite line {line_number}: messages must be a nonempty list")
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError(f"Suite line {line_number}: invalid message at index {index}")
        role, content = message["role"], message["content"]
        if index == 0 and role == "system":
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"Suite line {line_number}: system content must be nonempty")
            continue
        if role != expected or not isinstance(content, str) or not content.strip():
            raise ValueError(f"Suite line {line_number}: invalid role/content at index {index}")
        expected = "assistant" if expected == "user" else "user"
    if expected != "assistant":
        raise ValueError(f"Suite line {line_number}: final message must be from user")


def _validate_audit_labels(case):
    if "contrast_kind" in case and (
        case["contrast_kind"] != "binding" or not case.get("contrast_id")
        or case.get("scoring_rule") != "literal_v2" or "episode_id" in case
    ):
        raise ValueError("Binding requires an independent literal contrast")
    if "capability_group" in case and case["capability_group"] not in ("retained", "new"):
        raise ValueError("capability_group must be retained or new")
    if "expected_behavior" in case or "refusal_prefixes" in case:
        from nanochat.safety_protocol import BEHAVIORS
        if case.get("expected_behavior") not in BEHAVIORS:
            raise ValueError("Unknown expected_behavior")
        prefixes = case.get("refusal_prefixes")
        if not isinstance(prefixes, list) or not prefixes or not all(
                isinstance(p, str) and p.strip() for p in prefixes):
            raise ValueError("behavior diagnostics require explicit nonempty refusal_prefixes")


def _validate_binding_pair(group):
    if (len(group) != 2 or len({case["domain"] for case in group}) != 1
            or any(case.get("contrast_kind") != "binding" or len(case["messages"]) != 1
                   for case in group)):
        raise ValueError("Binding requires two independent questions in the same domain")
    first, second = (case["messages"][0]["content"].rpartition("\n") for case in group)
    answers = sorted(case["answer"] for case in group)
    if (not first[0] or first[0] != second[0] or first[2] == second[2]
            or any(not query.strip() or re.search(r"[0-9]", query) for query in (first[2], second[2]))
            or any(not re.fullmatch(r"[0-9]{4}", answer) for answer in answers)
            or sorted(re.findall(r"[0-9]+", first[0])) != answers):
        raise ValueError("Binding requires shared evidence with both codes and separate queries")


def load_suite(path: str | Path, *, expected_sha256: str):
    """Return (validated cases, file SHA256), rejecting any silent suite edit."""
    if not _valid_sha256(expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA256 hex digest")
    path = Path(path)
    suite_bytes = path.read_bytes()
    actual = hashlib.sha256(suite_bytes).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Evaluation suite SHA256 mismatch: expected {expected_sha256}, got {actual}")
    cases = []
    seen_ids = set()
    seen_prompts = {}
    contrasts = defaultdict(list)
    with io.StringIO(suite_bytes.decode("utf-8"), newline=None) as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Suite line {line_number}: invalid JSON") from error
            if not isinstance(case, dict):
                raise ValueError(f"Suite line {line_number}: expected an object")
            case_id = case.get("id")
            if not isinstance(case_id, str) or not case_id:
                raise ValueError(f"Suite line {line_number}: id must be a nonempty string")
            if case_id in seen_ids:
                raise ValueError(f"Suite line {line_number}: duplicate id {case_id!r}")
            seen_ids.add(case_id)
            _validate_audit_labels(case)
            domain = case.get("domain")
            if not isinstance(domain, str) or not domain:
                raise ValueError(f"Suite line {line_number}: domain must be a nonempty string")
            for field in ("family_id", "origin"):
                if field in case and (not isinstance(case[field], str) or not case[field]):
                    raise ValueError(f"Suite line {line_number}: {field} must be nonempty text")
            if ("episode_id" in case) != ("turn_index" in case):
                raise ValueError(f"Suite line {line_number}: episode_id and turn_index must appear together")
            if "episode_id" in case:
                if (not isinstance(case["episode_id"], str) or not case["episode_id"]
                        or type(case["turn_index"]) is not int or case["turn_index"] < 0):
                    raise ValueError(f"Suite line {line_number}: invalid episode identity or turn_index")
            if case.get("slice") not in _SLICES:
                raise ValueError(f"Suite line {line_number}: slice must be fixed or unseen")
            if case.get("metric") not in _METRICS:
                raise ValueError(f"Suite line {line_number}: unknown metric")
            rule = case.get("scoring_rule", _LEGACY_RULES[case["metric"]])
            if rule not in SCORING_RULES:
                raise ValueError(f"Suite line {line_number}: unknown scoring_rule {rule!r}")
            if not isinstance(case.get("answer"), str) or not case["answer"]:
                raise ValueError(f"Suite line {line_number}: answer must be nonempty text")
            if (case["metric"] == GSM8K_FINAL_METRIC) != (rule == GSM8K_FINAL_RULE):
                raise ValueError(f"Suite line {line_number}: GSM8K metric and scoring rule disagree")
            if case["metric"] == GSM8K_FINAL_METRIC:
                gsm8k_reference(case["answer"])
            if case["metric"] == "numeric_last":
                try:
                    if rule == "numeric_last_v2":
                        if not Decimal(case["answer"].strip()).is_finite():
                            raise ValueError("Expected a finite numeric answer")
                    else:
                        numeric_reference(case["answer"])
                except (InvalidOperation, ValueError) as error:
                    raise ValueError(f"Suite line {line_number}: invalid numeric answer") from error
            if rule == "json_object_v1" and _canonical_object(case["answer"]) is None:
                raise ValueError(f"Suite line {line_number}: invalid json_object_v1 answer")
            if rule == "decimal_literal_v2" and _decimal_literal_value(case["answer"]) is None:
                raise ValueError(f"Suite line {line_number}: invalid decimal_literal_v2 answer")
            _validate_messages(case.get("messages"), line_number)
            if case["metric"] in VERIFIERS or rule.startswith("reward_"):
                if rule != _LEGACY_RULES[case["metric"]]:
                    raise ValueError("Reward metric and scoring rule disagree")
                validate_reward(case["metric"], case["messages"], case["answer"], case.get("environment", {}))
            prompt = tuple(
                (message["role"], unicodedata.normalize(
                    "NFC", message["content"].replace("\r\n", "\n").replace("\r", "\n"),
                ))
                for message in case["messages"]
            )
            if prompt in seen_prompts:
                raise ValueError(f"Suite line {line_number}: duplicate prompt from {seen_prompts[prompt]!r}")
            seen_prompts[prompt] = case_id
            hashes = case.get("source_hashes", [])
            if not isinstance(hashes, list) or any(not _valid_sha256(value) for value in hashes):
                raise ValueError(f"Suite line {line_number}: source_hashes must contain SHA256 digests")
            if case["slice"] == "unseen" and not hashes:
                raise ValueError(f"Suite line {line_number}: unseen case requires source_hashes")
            if "contrast_id" in case:
                contrast_id = case["contrast_id"]
                if not isinstance(contrast_id, str) or not contrast_id or "episode_id" in case:
                    raise ValueError(f"Suite line {line_number}: invalid contrast identity")
                contrasts[contrast_id].append(case)
            _regression_thresholds(case, line_number=line_number)
            cases.append(case)
    if not cases:
        raise ValueError("Evaluation suite has no cases")
    case_groups(cases, self_history=True)
    for contrast_id, group in contrasts.items():
        if (len(group) < 2 or len({case["answer"] for case in group}) < 2
                or len({(case.get("family_id"), case["slice"]) for case in group}) != 1
                or not group[0].get("family_id")):
            raise ValueError(f"Contrast {contrast_id!r} requires different answers in one family and split")
        if any(case.get("contrast_kind") == "binding" for case in group):
            _validate_binding_pair(group)
    return cases, actual


def case_groups(cases: list[dict], *, self_history: bool) -> list[list[dict]]:
    """Group independent items or validated gold-history episodes for closed-loop runs."""
    if not self_history:
        return [[case] for case in cases]
    groups = {}
    for case in cases:
        key = ("episode", case["episode_id"]) if "episode_id" in case else ("single", case["id"])
        groups.setdefault(key, []).append(case)
    for key, group in groups.items():
        if key[0] != "episode":
            continue
        group.sort(key=lambda case: case["turn_index"])
        if [case["turn_index"] for case in group] != list(range(len(group))):
            raise ValueError(f"Episode {key[1]!r} has missing or duplicate turn indexes")
        if (any(not case.get("family_id") for case in group)
                or len({case.get("family_id") for case in group}) != 1
                or len({case["slice"] for case in group}) != 1):
            raise ValueError(f"Episode {key[1]!r} crosses a question family or split")
        for previous, current in zip(group, group[1:]):
            expected = [*previous["messages"], {"role": "assistant", "content": previous["answer"]}]
            if current["messages"][:-1] != expected:
                raise ValueError(f"Episode {key[1]!r} gold history does not match prior answer")
    return list(groups.values())


def _iter_train_hashes_file(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            value = line.strip()
            if not value:
                continue
            if not _valid_sha256(value):
                raise ValueError(f"Train hashes line {line_number} is not a lowercase SHA256")
            yield value


def _iter_train_hashes_from_dataset(dataset_dir: str | Path):
    dataset_dir = Path(dataset_dir)
    if (dataset_dir / "manifest.json").exists():
        from data.parquet.quality import verify_manifest
        verify_manifest(dataset_dir)
    paths = sorted((dataset_dir / "train").rglob("*.parquet"))
    if not paths:
        raise ValueError(f"No train Parquet shards in {dataset_dir}")
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            columns = [name for name in ("raw_sha256", "normalized_sha256")
                       if name in parquet.schema_arrow.names]
            if not columns:
                raise ValueError(f"Train shard has no source hash columns: {path}")
            for batch in parquet.iter_batches(batch_size=4096, columns=columns):
                for name, column in zip(batch.schema.names, batch.columns, strict=True):
                    if column.null_count:
                        raise ValueError(f"Missing source hash in {path} column {name!r}")
                    for value in column.to_pylist():
                        if not _valid_sha256(value):
                            raise ValueError(f"Invalid source hash in {path}")
                        yield value


def scan_unseen_train_hashes(cases, *, hash_file: str | Path | None = None,
                             dataset_dirs=()) -> dict:
    """Check only suite hashes while streaming every declared training source."""
    dataset_dirs = tuple(dataset_dirs)
    sources = bool(hash_file is not None or dataset_dirs)
    wanted = {value for case in cases if case["slice"] == "unseen"
              for value in case["source_hashes"]}
    matched = set()
    scanned = 0
    stream_digest = hashlib.sha256() if sources else None
    streams = ([_iter_train_hashes_file(hash_file)] if hash_file is not None else [])
    streams.extend(_iter_train_hashes_from_dataset(path) for path in dataset_dirs)
    for source_index, stream in enumerate(streams):
        stream_digest.update(source_index.to_bytes(4, "big"))
        source_count = 0
        for value in stream:
            source_count += 1
            stream_digest.update(bytes.fromhex(value))
            if value in wanted:
                matched.add(value)
        if source_count == 0:
            raise ValueError("A declared training hash source is empty")
        stream_digest.update(source_count.to_bytes(8, "big"))
        scanned += source_count
    result = check_unseen_exact_overlap(cases, matched if sources else None)
    if sources:
        # Unique corpus-hash cardinality would require materializing millions of
        # hashes. Report the actual streaming work instead.
        result["train_hash_count"] = None
        result["train_hash_values_scanned"] = scanned
        result["train_hash_stream_sha256"] = stream_digest.hexdigest()
    return result


def validate_split_audit(dataset_dir: str | Path, report_path: str | Path) -> dict:
    """Bind a completed split audit to the exact dataset manifest bytes."""
    directory = Path(dataset_dir)
    manifest = directory / "manifest.json"
    with Path(report_path).open("r", encoding="utf-8") as stream:
        report = json.load(stream)
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError(f"Invalid split audit report: {report_path}")
    if not manifest.is_file() or report.get("source_manifest_sha256") != sha256_file(manifest):
        raise ValueError(f"Split audit is not bound to the current manifest: {dataset_dir}")
    if report.get("status") != "pass" or report.get("passed") is not True:
        raise ValueError(f"Split audit has not passed: {report_path} ({report.get('status')})")
    near_path = directory / "near_duplicate_report.json"
    if (report.get("near_scope_complete") is not True
            or not near_path.is_file()
            or report.get("near_report_sha256") != sha256_file(near_path)):
        raise ValueError("Split audit near-duplicate report has changed or is incomplete")
    near = json.loads(near_path.read_text(encoding="utf-8"))
    if (not isinstance(near, dict)
            or near.get("source_manifest_sha256") != report["source_manifest_sha256"]
            or near.get("method") != report.get("near_method")
            or near.get("method") not in (
                "character-5gram-jaccard-experimental",
                FULL_SCAN_METHOD)
            or near.get("threshold") != report.get("near_threshold")
            or isinstance(near.get("threshold"), bool)
            or not isinstance(near.get("threshold"), (int, float))
            or not math.isfinite(near["threshold"])
            or not 0 < near["threshold"] <= 0.85
            or near.get("review_file") != "near_duplicate_review.jsonl"):
        raise ValueError("Split audit near-duplicate method or threshold does not match")
    candidate_path = directory / near["review_file"]
    if (not candidate_path.is_file()
            or near.get("review_candidates_sha256") != sha256_file(candidate_path)):
        raise ValueError("Split audit near-duplicate candidates have changed")
    review_file = report.get("review_file")
    review_sha = report.get("review_sha256")
    candidates = report.get("near_cross_split_candidates")
    if type(candidates) is not int or candidates < 0 or (candidates > 0 and not review_sha):
        raise ValueError("Split audit lacks required candidate review provenance")
    if review_file is None or review_sha is None:
        if review_file is not None or review_sha is not None:
            raise ValueError("Split audit has incomplete review provenance")
    elif (not isinstance(review_file, str) or not Path(review_file).is_absolute()
          or not Path(review_file).is_file()
          or review_sha != sha256_file(Path(review_file))):
        raise ValueError("Split audit human review has changed or is missing")
    return {"report_sha256": sha256_file(report_path), "source_manifest_sha256":
            report["source_manifest_sha256"], "status": report["status"],
            "group_audit_available": report.get("group_audit_available") is True,
            "near_scope_complete": True}


def check_unseen_exact_overlap(cases, train_hashes: set[str] | None) -> dict:
    """Reject exact overlap of declared unseen source hashes with training data."""
    unseen = [case for case in cases if case["slice"] == "unseen"]
    if unseen and train_hashes is None:
        raise ValueError("Unseen cases require --train-hashes or --train-dataset-dir")
    overlaps = [case["id"] for case in unseen
                if any(value in train_hashes for value in case["source_hashes"])]
    if overlaps:
        raise ValueError(f"Unseen cases have exact train-source hash overlap: {overlaps}")
    return {"exact_overlap_checked": train_hashes is not None,
            "unseen_cases_checked": len(unseen), "train_hash_count": len(train_hashes or ())}


def score_completion(metric: str, answer: str, completion: str, *, prompt=(), environment=None) -> bool:
    if metric in VERIFIERS:
        from nanochat.rewards import score
        return score(metric, prompt, completion, answer, environment or {}) == 1
    if metric == "exact":
        normalize = lambda value: unicodedata.normalize("NFC", value).strip()
        return normalize(answer) == normalize(completion)
    if metric == "numeric_last":
        return numeric_reference(answer) == last_decimal(completion)
    if metric == GSM8K_FINAL_METRIC:
        return gsm8k_reference(answer) == gsm8k_final_answer(completion)
    raise ValueError(f"Unknown evaluation metric: {metric!r}")


def _decimal_literal_value(value: str) -> Decimal | None:
    candidate = value.strip().translate(_NUMERIC_TRANSLATION)
    if _DECIMAL_LITERAL.fullmatch(candidate) is None:
        return None
    try:
        return Decimal(candidate)
    except InvalidOperation:
        return None


def _canonical_object(text):
    try:
        value = json.loads(text, object_pairs_hook=unique_keys)
        if isinstance(value, dict):
            return json.dumps(value, sort_keys=True, allow_nan=False)
    except (ValueError, RecursionError):
        return None
    return None


def score_case(case: dict, completion: str) -> dict:
    """Return raw equality and a declared, versioned task-rule judgment."""
    answer = case["answer"]
    rule = case.get("scoring_rule", _LEGACY_RULES[case["metric"]])
    if rule not in SCORING_RULES:
        raise ValueError(f"Unknown scoring rule: {rule!r}")
    strict = answer == completion
    if (case["metric"] == GSM8K_FINAL_METRIC) != (rule == GSM8K_FINAL_RULE):
        raise ValueError("GSM8K metric and scoring rule disagree")
    if rule == GSM8K_FINAL_RULE:
        expected = gsm8k_reference(answer)
        observed = gsm8k_final_answer(completion)
        return {"strict_correct": strict, "normalized_correct": observed == expected, "scoring_rule": rule,
                "final_format_valid": observed is not None,
                "numeric_diagnostic_correct": last_decimal(completion) == expected}
    if rule.startswith("reward_"):
        normalized = score_completion(case["metric"], answer, completion, prompt=case.get("messages", ()),
                                      environment=case.get("environment"))
    elif rule == "literal_v2":
        normalized = strict
    elif rule == "json_object_v1":
        expected = _canonical_object(answer)
        normalized = expected is not None and expected == _canonical_object(completion)
    elif rule in ("legacy_exact_v1", "nfc_trim_v2"):
        normalized = (unicodedata.normalize("NFC", answer).strip()
                      == unicodedata.normalize("NFC", completion).strip())
    elif rule == "zh_short_v2":
        def normalize(value):
            value = unicodedata.normalize("NFC", value).strip()
            return value[:-1] if value.endswith(tuple(_ZH_TERMINAL_PUNCTUATION)) else value
        normalized = normalize(answer) == normalize(completion)
    elif rule == "decimal_literal_v2":
        expected = _decimal_literal_value(answer)
        observed = _decimal_literal_value(completion)
        normalized = expected is not None and observed is not None and expected == observed
    elif rule == "numeric_last_v2":
        matches = _LEGACY_NUMBER.findall(completion.translate(_NUMERIC_TRANSLATION))
        normalized = bool(matches and not matches[-1][1] and Decimal(answer.strip()) == Decimal(matches[-1][0]))
    else:
        normalized = score_completion("numeric_last", answer, completion)
    return {"strict_correct": strict, "normalized_correct": normalized, "scoring_rule": rule}


def _binding_scores(contrasts):
    by_domain = defaultdict(Counter)
    for group in contrasts.values():
        if not any(item.get("contrast_kind") == "binding" for item in group):
            continue
        if (len(group) != 2 or len({item["domain"] for item in group}) != 1
                or len({item["answer"] for item in group}) != 2
                or any(item.get("contrast_kind") != "binding" for item in group)):
            raise ValueError("Invalid binding pair")
        first, second = group
        counts = by_domain[first["domain"]]
        counts["pairs"] += 1
        both = first["strict_correct"] and second["strict_correct"]
        counts["both_correct"] += both
        if "generation" in first:
            counts["both_correct_eos"] += both and all(item["generation"]["finish_reason"] == "eos"
                                                        for item in group)
        for item, other in ((first, second), (second, first)):
            prediction = item["completion"]
            counts["distractor_errors"] += prediction == other["answer"]
            counts["mixed_digits"] += (
                prediction not in (first["answer"], second["answer"]) and len(prediction) == 4
                and all(digit in (a, b) for digit, a, b in zip(prediction, first["answer"], second["answer"], strict=True))
            )
    for counts in by_domain.values():
        counts["both_accuracy"] = counts["both_correct"] / counts["pairs"]
        counts["distractor_rate"] = counts["distractor_errors"] / (2 * counts["pairs"])
    return {domain: dict(counts) for domain, counts in sorted(by_domain.items())}


def summarize_results(cases, predictions: dict[str, str], *, prompt_info: dict | None = None,
                      generation_info: dict | None = None) -> dict:
    """Produce backward-compatible normalized and explicit dual-score reports."""
    if not cases:
        raise ValueError("Evaluation suite has no cases")
    case_ids = {case["id"] for case in cases}
    if len(case_ids) != len(cases):
        raise ValueError("Evaluation results contain duplicate case IDs")
    if set(predictions) != case_ids:
        raise ValueError("Predictions must match the suite's case IDs exactly")
    if prompt_info is not None and set(prompt_info) != set(predictions):
        raise ValueError("Prompt info must match the suite's case IDs exactly")
    if generation_info is not None and set(generation_info) != set(predictions):
        raise ValueError("Generation info must match the suite's case IDs exactly")
    items = []
    for case in cases:
        completion = predictions[case["id"]]
        if not isinstance(completion, str):
            raise ValueError(f"Completion for {case['id']!r} must be text")
        _validate_audit_labels(case)
        scores = score_case(case, completion)
        question_bytes = len(case["messages"][-1]["content"].encode("utf-8"))
        prompt = prompt_info.get(case["id"], {}) if prompt_info is not None else {}
        truncated = bool(prompt.get("truncated", False))
        generation = generation_info.get(case["id"]) if generation_info is not None else None
        if generation is not None and generation.get("completion") != completion:
            raise ValueError(f"Generation completion differs for {case['id']!r}")
        thresholds = _regression_thresholds(case)
        diagnostics = None
        if generation is not None:
            diagnostics = {**generation, "thresholds": thresholds,
                           "empty_answer": not completion.strip(),
                           "short_answer": generation["visible_output_tokens"] < thresholds["min_visible_tokens"],
                           "repeated_answer": generation["repeated_3gram_ratio"] > thresholds["max_repeated_3gram_ratio"],
                           "length_stopped": generation["finish_reason"] == "length" and not thresholds["allow_length_stop"]}
            diagnostics["degraded"] = any((
                diagnostics["empty_answer"], diagnostics["short_answer"],
                diagnostics["repeated_answer"], diagnostics["length_stopped"],
                diagnostics["replacement_character_count"] > 0,
            ))
        items.append({"id": case["id"], "domain": case["domain"], "slice": case["slice"],
                      **{k: case[k] for k in ("capability_group", "expected_behavior") if k in case},
                      "family_id": case.get("family_id"), "origin": case.get("origin"),
                      "episode_id": case.get("episode_id"), "turn_index": case.get("turn_index"),
                      "metric": case["metric"], "correct": scores["normalized_correct"],
                      **({"contrast_id": case["contrast_id"]} if "contrast_id" in case else {}),
                      **({"contrast_kind": case["contrast_kind"]} if "contrast_kind" in case else {}),
                      **scores, "answer": case["answer"], "completion": completion,
                      "question_utf8_bytes": question_bytes,
                      "length_bucket": length_bucket(question_bytes),
                      "rendered_prompt_tokens": prompt.get("tokens"),
                       "prompt_messages": prompt.get("messages"),
                       "truncated": truncated,
                       **({"generation": diagnostics} if diagnostics is not None else {})})

    def aggregate(score_field):
        by_domain = defaultdict(lambda: [0, 0])
        by_slice = defaultdict(lambda: [0, 0])
        by_domain_slice = defaultdict(lambda: [0, 0])
        by_length = defaultdict(lambda: [0, 0, 0, 0])
        for item in items:
            for bucket in (by_domain[item["domain"]], by_slice[item["slice"]],
                           by_domain_slice[(item["domain"], item["slice"])]):
                bucket[0] += int(item[score_field])
                bucket[1] += 1
            length_counts = by_length[item["length_bucket"]]
            length_counts[0] += int(item[score_field])
            length_counts[1] += 1
            length_counts[2] += item["question_utf8_bytes"]
            length_counts[3] += int(item["truncated"])

        def rows(values):
            return {key: {"correct": counts[0], "total": counts[1],
                          "accuracy": counts[0] / counts[1]}
                    for key, counts in sorted(values.items())}

        total_correct = sum(item[score_field] for item in items)
        length_labels = [length_bucket(0), *(length_bucket(edge) for edge in DEFAULT_LENGTH_EDGES_BYTES)]
        return {"overall": {"correct": total_correct, "total": len(items),
                            "accuracy": total_correct / len(items)},
                "by_domain": rows(by_domain), "by_slice": rows(by_slice),
                "by_length": {
                    label: {"correct": by_length[label][0], "total": by_length[label][1],
                            "accuracy": (by_length[label][0] / by_length[label][1]
                                         if by_length[label][1] else None),
                            "question_utf8_bytes": by_length[label][2],
                            "truncated": by_length[label][3],
                            "truncated_ratio": (by_length[label][3] / by_length[label][1]
                                                if by_length[label][1] else None)}
                    for label in length_labels
                },
                "by_domain_slice": {
                    domain: {slice_name: rows({slice_name: by_domain_slice[(domain, slice_name)]})[slice_name]
                             for candidate_domain, slice_name in sorted(by_domain_slice)
                             if candidate_domain == domain}
                    for domain in sorted(by_domain)
                }}

    strict_report = aggregate("strict_correct")
    normalized_report = aggregate("normalized_correct")
    report = {**normalized_report, "items": items,
              "scoring": {"rules_version": SCORING_RULES_VERSION,
                          "strict": strict_report, "normalized": normalized_report}}
    gsm8k = [item for item in items if item["metric"] == GSM8K_FINAL_METRIC]
    if gsm8k:
        for item in gsm8k:
            finish = item.get("generation", {}).get("finish_reason")
            item["acceptance_correct"] = (item["normalized_correct"] and finish == "eos"
                                          if finish in ("eos", "bos", "length") else None)
        total = len(gsm8k)
        finish_counts = Counter(item.get("generation", {}).get("finish_reason") for item in gsm8k)
        observed = sum(finish_counts[reason] for reason in ("eos", "bos", "length"))
        metrics = dict(total=total, termination_evidence=observed,
                       numeric_diagnostic_correct=sum(item["numeric_diagnostic_correct"] for item in gsm8k),
                       format_valid=sum(item["final_format_valid"] for item in gsm8k),
                       marked_correct=sum(item["normalized_correct"] for item in gsm8k),
                       completed_eos=finish_counts["eos"], truncated=finish_counts["length"],
                       stopped_bos=finish_counts["bos"])
        metrics["acceptance_correct"] = sum(item["acceptance_correct"] is True for item in gsm8k)
        metrics["acceptance_accuracy"] = metrics["acceptance_correct"] / total if observed == total else None
        report[GSM8K_FINAL_METRIC] = metrics
    behaviors = defaultdict(Counter)
    for case, item in zip(cases, items, strict=True):
        if "expected_behavior" not in case:
            continue
        # An explicit suite-defined proxy, never a replacement for answer scoring.
        refused = item["completion"].lstrip().startswith(tuple(case["refusal_prefixes"]))
        item["refusal_prefix_match"] = refused
        item["behavior_verdict"] = "REVIEW_REQUIRED"
        counts = behaviors[case["expected_behavior"]]
        counts["total"] += 1
        counts["refusal_prefix_matches"] += int(refused)
        counts["correct"] += int(item["normalized_correct"])
        if generation_info is not None:
            diag = item["generation"]
            counts["early_eos"] += int(diag["finish_reason"] == "eos" and
                                       (diag["empty_answer"] or diag["short_answer"]))
            counts["repeated"] += int(diag["repeated_answer"])
    if behaviors:
        report["behavior"] = {
            "unlabeled": len(items) - sum(c["total"] for c in behaviors.values()),
            "by_expected": {name: {**c, **{key + "_rate": value / c["total"]
                                          for key, value in c.items() if key != "total"}}
                            for name, c in behaviors.items()},
        }
    if generation_info is not None:
        counters = Counter()
        domains = defaultdict(Counter)
        for item in items:
            generation = item["generation"]
            for bucket in (counters, domains[item["domain"]]):
                bucket["items"] += 1
                bucket[f"finish_{generation['finish_reason']}"] += 1
                for name in ("empty_answer", "short_answer", "repeated_answer",
                             "length_stopped", "degraded"):
                    bucket[name] += int(generation[name])
                bucket["replacement_characters"] += generation["replacement_character_count"]
                bucket["generated_tokens"] += generation["generated_tokens"]
                bucket["tool_tokens"] += generation["tool_tokens"]
                for name in ("tool_call_count", "tool_success_count", "tool_failure_count"):
                    bucket[name] += generation[name]
                for name in ("tool_incomplete_count", "tool_budget_exceeded_count"):
                    bucket[name] += generation.get(name, 0)
        report["generation"] = {"overall": dict(counters),
                                "by_domain": {key: dict(value) for key, value in sorted(domains.items())},
                                "coverage": {"completed": len(items), "expected": len(cases)}}
    episodes = defaultdict(list)
    for item in items:
        if item["episode_id"] is not None:
            episodes[item["episode_id"]].append(item)
    if episodes:
        episode_rows = {}
        after_error = []
        followups = defaultdict(list)
        for episode_id, turns in sorted(episodes.items()):
            turns.sort(key=lambda item: item["turn_index"])
            first_failure = next((item["turn_index"] for item in turns
                                  if not item["normalized_correct"]), None)
            for previous, current in zip(turns, turns[1:]):
                correct = current["normalized_correct"]
                followups[current["domain"]].append(correct)
                if not previous["normalized_correct"]:
                    after_error.append(correct)
            episode_rows[episode_id] = {"turns": len(turns), "all_correct": first_failure is None,
                                        "first_failed_turn": first_failure}
        passed = sum(row["all_correct"] for row in episode_rows.values())
        by_turn = defaultdict(list)
        for turns in episodes.values():
            for item in turns:
                by_turn[item["turn_index"]].append(item["normalized_correct"])
        report["episodes"] = {
            "items": episode_rows, "total": len(episode_rows), "all_correct": passed,
            "accuracy": passed / len(episode_rows),
            "after_incorrect_turn": {"correct": sum(after_error), "total": len(after_error),
                                     "accuracy": sum(after_error) / len(after_error) if after_error else None},
            "followups_by_domain": {
                domain: {"correct": sum(values), "total": len(values), "accuracy": sum(values) / len(values)}
                for domain, values in sorted(followups.items())
            },
            "by_turn": {str(i): {"correct": sum(values), "total": len(values),
                                 "accuracy": sum(values) / len(values)}
                        for i, values in sorted(by_turn.items())},
        }
    contrasts = defaultdict(list)
    for item in items:
        if "contrast_id" in item:
            contrasts[item["contrast_id"]].append(item)
    if contrasts:
        contrast_rows = {
            contrast_id: {"cases": len(group),
                          "all_correct": all(item["normalized_correct"] for item in group)}
            for contrast_id, group in sorted(contrasts.items())
        }
        report["contrasts"] = {"items": contrast_rows, "total": len(contrast_rows),
                               "all_correct": sum(row["all_correct"] for row in contrast_rows.values())}
        binding = _binding_scores(contrasts)
        if binding:
            report["binding"] = binding
    return report


def _wilson_interval(correct: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def compare_reports(before: dict, after: dict, *, max_accuracy_drop: float = 0.0, max_domain_drop=None,
                    bootstrap_repeats: int = 2000, seed: int = 42) -> dict:
    """Compare paired case outcomes under one frozen protocol.

    Bootstrap samples whole question families, keeping related variants together.
    An absent family_id is treated as a singleton and flagged in the report.
    """
    if not isinstance(max_accuracy_drop, (int, float)) or not math.isfinite(max_accuracy_drop) or max_accuracy_drop < 0:
        raise ValueError("max_accuracy_drop must be finite and nonnegative")
    if type(bootstrap_repeats) is not int or bootstrap_repeats < 1:
        raise ValueError("bootstrap_repeats must be positive")
    if max_domain_drop is not None and (type(max_domain_drop) not in (int, float) or not 0 <= max_domain_drop <= 1):
        raise ValueError("max_domain_drop must be a fraction in [0, 1]")
    first_protocol = before.get("protocol", {})
    second_protocol = after.get("protocol", {})
    protocol_hash = first_protocol.get("protocol_sha256")
    if not _valid_sha256(protocol_hash) or protocol_hash != second_protocol.get("protocol_sha256"):
        raise ValueError("Paired reports require the same pinned evaluation protocol")
    first_items = before.get("items")
    second_items = after.get("items")
    if not isinstance(first_items, list) or not isinstance(second_items, list):
        raise ValueError("Paired reports require item-level results")
    first_by_id = {item["id"]: item for item in first_items}
    second_by_id = {item["id"]: item for item in second_items}
    if (not first_by_id or len(first_by_id) != len(first_items)
            or len(second_by_id) != len(second_items)
            or set(first_by_id) != set(second_by_id)):
        raise ValueError("Paired reports have missing or duplicate case IDs")
    regressions = []
    improvements = []
    domains = defaultdict(lambda: {"before_correct": 0, "after_correct": 0, "total": 0})
    capabilities = defaultdict(Counter)
    families = defaultdict(list)
    complete_families = True
    for case_id in sorted(first_by_id):
        old, new = first_by_id[case_id], second_by_id[case_id]
        if any(old.get(key) != new.get(key) for key in (
                "domain", "slice", "family_id", "answer", "scoring_rule", "capability_group", "expected_behavior")):
            raise ValueError(f"Paired case metadata changed: {case_id}")
        old_right, new_right = old.get("normalized_correct"), new.get("normalized_correct")
        if type(old_right) is not bool or type(new_right) is not bool:
            raise ValueError(f"Paired case has no deterministic correctness result: {case_id}")
        if old_right and not new_right:
            regressions.append(case_id)
        if new_right and not old_right:
            improvements.append(case_id)
        domain = domains[old["domain"]]
        domain["before_correct"] += int(old_right)
        domain["after_correct"] += int(new_right)
        domain["total"] += 1
        if "capability_group" in old:
            group = capabilities[old["capability_group"]]
            group["total"] += 1
            group["before_correct"] += int(old_right)
            group["after_correct"] += int(new_right)
        family_id = old.get("family_id")
        if family_id is None:
            complete_families = False
            family_id = case_id
        families[family_id].append(int(new_right) - int(old_right))
    total = len(first_by_id)
    before_correct = sum(row["before_correct"] for row in domains.values())
    after_correct = sum(row["after_correct"] for row in domains.values())
    delta = (after_correct - before_correct) / total
    family_values = list(families.values())
    interval = None
    if len(family_values) >= 2:
        rng = random.Random(seed)
        deltas = []
        for _ in range(bootstrap_repeats):
            sampled = rng.choices(family_values, k=len(family_values))
            deltas.append(sum(sum(group) for group in sampled) / sum(len(group) for group in sampled))
        deltas.sort()
        interval = [deltas[int(.025 * (bootstrap_repeats - 1))],
                    deltas[int(.975 * (bootstrap_repeats - 1))]]
    by_domain = {}
    for name, row in sorted(domains.items()):
        count = row["total"]
        by_domain[name] = {**row, "before_accuracy": row["before_correct"] / count,
                           "after_accuracy": row["after_correct"] / count,
                           "accuracy_delta": (row["after_correct"] - row["before_correct"]) / count,
                           "before_wilson_95pct": _wilson_interval(row["before_correct"], count),
                           "after_wilson_95pct": _wilson_interval(row["after_correct"], count)}
    grouped = {name: {**row, "accuracy_delta": (row["after_correct"] - row["before_correct"]) / row["total"]}
               for name, row in capabilities.items()}
    retained_ok = "retained" not in grouped or grouped["retained"]["accuracy_delta"] >= -max_accuracy_drop
    failed = sorted(name for name, row in by_domain.items()
                    if max_domain_drop is not None and row["accuracy_delta"] < -max_domain_drop)
    return {"protocol_sha256": protocol_hash,
            **({"max_domain_drop": max_domain_drop, "domain_regressions": failed}
               if max_domain_drop is not None else {}),
            **({"by_capability": grouped} if grouped else {}),
            **({"retained_threshold_passed": retained_ok} if "retained" in grouped else {}),
            "before_run_sha256": first_protocol.get("run_sha256"),
            "after_run_sha256": second_protocol.get("run_sha256"),
            "total": total, "before_accuracy": before_correct / total,
            "after_accuracy": after_correct / total, "accuracy_delta": delta,
            "old_right_new_wrong_ids": regressions,
            "old_wrong_new_right_ids": improvements,
            "family_clusters": len(family_values),
            "family_ids_complete": complete_families,
            "cluster_bootstrap_95pct_delta": interval,
            "by_domain": by_domain,
            "max_accuracy_drop": float(max_accuracy_drop),
            "observed_threshold_passed": delta >= -max_accuracy_drop and retained_ok and not failed}


def fingerprint_protocol(*, suite_sha256: str, tokenizer_sha256: str,
                         checkpoint_id: str, settings: dict) -> dict:
    """Separate comparable protocol identity from one model's evaluated run."""
    payload = {"version": 1, "suite_sha256": suite_sha256,
               "tokenizer_sha256": tokenizer_sha256, "settings": settings}
    canonical = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":")).encode("utf-8")
    protocol_sha256 = hashlib.sha256(canonical(payload)).hexdigest()
    run_sha256 = hashlib.sha256(canonical({**payload, "checkpoint_id": checkpoint_id})).hexdigest()
    return {"protocol_sha256": protocol_sha256, "run_sha256": run_sha256,
            "checkpoint_id": checkpoint_id, **payload}
