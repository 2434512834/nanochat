"""Evaluate the BASE cleaner's ordered accept/reject path without publishing data."""

from bisect import insort
from collections import Counter
import json

from data.base.prepare_base_dialogue import (
    RULE_VERSION, normalize_messages, normalized_dialogue_key, render_dialogue,
)
from nanochat.fingerprints import canonical_json_sha256
from nanochat.fingerprints import strict_json_loads
from pathlib import Path

TEXT_RULES = frozenset(("high_risk_text", "personal_information", "traditional_or_mixed_chinese",
                       "japanese_kana", "hangul_without_han"))

def load_policy(path):
    policy = {"ignore_text_rules": [], "min_complete_turns": 2, "require_han": True,
              "exact_dedup": True, "normalized_dedup": True, "review_sample_seed": 0}
    if path:
        overrides = strict_json_loads(path.read_bytes(), source=path)
        if not isinstance(overrides, dict) or overrides.keys() - policy.keys():
            raise ValueError("invalid cleaning simulation policy keys")
        policy.update(overrides)
    ignored = policy["ignore_text_rules"]
    if (not isinstance(ignored, list) or any(not isinstance(rule, str) or rule not in TEXT_RULES for rule in ignored)
            or type(policy["min_complete_turns"]) is not int or policy["min_complete_turns"] < 1
            or type(policy["review_sample_seed"]) is not int
            or any(type(policy[key]) is not bool for key in ("require_han", "exact_dedup", "normalized_dedup"))):
        raise ValueError("invalid cleaning simulation policy values")
    return policy


def assess(messages, reason, signals, delta, findings, policy):
    raw_tokens = sum(
        length * count for (section, length), count in delta.items() if section == "message_tokens"
    ) if signals.tokenizer and reason is None else None
    record = {
        "reason": reason, "raw_tokens": raw_tokens,
        "before_script": next((label for section, label in delta if section == "dialogue_script"), None),
        "before_turns": next((label for section, label in delta if section == "turns"), None),
        "signals": sorted({item["category"] for item in findings if item["category"] in (
            "pii", "secret", "marketing_phrase", "traffic_prompt", "ends_with_user", "private_use",
        )}),
    }
    observed = set()
    if reason is None:
        render_options = {"min_complete_turns": policy["min_complete_turns"], "require_han": policy["require_han"]}
        # Evaluate text gates independently of each other where a message can
        # be normalized. Ordered rejection is evaluated separately below.
        try:
            independent = normalize_messages(messages, signals.to_simplified, ignored_rules=TEXT_RULES,
                                             observed=observed)
            render_dialogue(independent, signals.long_message, observed=observed, **render_options)
        except ValueError as exc:
            observed.add(str(exc))
        try:
            cleaned = normalize_messages(messages, signals.to_simplified, ignored_rules=policy["ignore_text_rules"])
            rendered_result = render_dialogue(cleaned, signals.long_message, **render_options)
        except ValueError as exc:
            record["reason"] = str(exc)
        else:
            rendered, _, turns, _, _ = rendered_result
            record.update(digest=canonical_json_sha256(rendered), normalized=normalized_dialogue_key(cleaned),
                          after_script=signals.classify_script([text for _, text in cleaned])[0], after_turns=turns,
                          rendered_tokens=len(signals.encode(rendered, ordinary=True)) if signals.tokenizer else None)
    record["observed_rules"] = sorted(observed | ({record["reason"]} if record["reason"] else set()))
    return json.dumps(record, ensure_ascii=True)


def report(db, inputs, has_tokenizer, policy):
    db.executescript("""
        CREATE TEMP TABLE simulated_dialogues (digest TEXT, normalized TEXT);
        CREATE INDEX simulated_exact ON simulated_dialogues(digest);
        CREATE INDEX simulated_normalized ON simulated_dialogues(normalized);
    """)
    counts = Counter()
    rule_rows = {}
    source_rows = {}
    before_languages, after_languages = Counter(), Counter()
    before_turns, after_turns = Counter(), Counter()
    combinations = Counter()
    independent_hits, formal_overlaps = Counter(), Counter()
    rejected_examples = {}
    raw_total = dropped_total = rendered_total = 0
    tokenized = 0
    for file_id, line, record, digest, payload in db.execute(
        "SELECT file, line, record, raw_sha256, simulation FROM record_index "
        "WHERE simulation IS NOT NULL ORDER BY file, cursor"
    ):
        row = json.loads(payload)
        source = inputs[file_id]["source"]
        source_counts = source_rows.setdefault(source, Counter())
        counts["input"] += 1
        source_counts["input"] += 1
        reason = row["reason"]
        observed = set(row["observed_rules"])
        if reason is None:
            exact, normalized = db.execute(
                "SELECT EXISTS(SELECT 1 FROM simulated_dialogues WHERE digest = ?), "
                "EXISTS(SELECT 1 FROM simulated_dialogues WHERE normalized = ?)",
                (row["digest"], row["normalized"]),
            ).fetchone()
            if exact:
                observed.add("duplicate")
            if normalized:
                observed.add("normalized_duplicate")
            if exact and policy["exact_dedup"]:
                reason = "duplicate"
            elif normalized and policy["normalized_dedup"]:
                reason = "normalized_duplicate"
            else:
                db.execute("INSERT INTO simulated_dialogues VALUES (?, ?)", (row["digest"], row["normalized"]))
        raw_tokens = row["raw_tokens"]
        if raw_tokens is not None:
            tokenized += 1
            raw_total += raw_tokens
        if row["before_script"] is not None:
            before_languages[row["before_script"]] += 1
            before_turns[row["before_turns"]] += 1
        if row["signals"]:
            combinations[" + ".join(row["signals"])] += 1
        independent_hits.update(observed)
        if len(observed) > 1:
            formal_overlaps[" + ".join(sorted(observed))] += 1
        if reason is None:
            counts["retained"] += 1
            source_counts["retained"] += 1
            rendered_total += row["rendered_tokens"] or 0
            after_languages[row["after_script"]] += 1
            after_turns[row["after_turns"]] += 1
        else:
            counts["rejected"] += 1
            source_counts["rejected"] += 1
            rule = rule_rows.setdefault(reason, Counter())
            rule["records"] += 1
            examples = rejected_examples.setdefault(reason, [])
            priority = canonical_json_sha256([policy["review_sample_seed"], file_id, line, record, digest,
                                              inputs[file_id]["sha256"]])
            example = {"file": inputs[file_id]["path"], "line": line, "record": record, "raw_sha256": digest}
            insort(examples, (priority, counts["input"], example))
            if len(examples) > 10:
                examples.pop()
            if raw_tokens is not None:
                rule["records_with_raw_tokens"] += 1
                rule["raw_tokens"] += raw_tokens
                dropped_total += raw_tokens
    return {
        "cleaner_rules": RULE_VERSION,
        "policy": policy,
        "independent_evaluable_rule_hits": dict(independent_hits),
        "evaluable_rule_overlaps": dict(formal_overlaps),
        "independent_scope": "Available rules on normalizable messages and structurally evaluable dialogues. "
                             "Duplicate hits compare with prior retained records for policy-eligible rows.",
        "first_rejection_examples": {reason: [item for _, _, item in examples]
                                     for reason, examples in rejected_examples.items()},
        "counts": {name: counts[name] for name in ("input", "retained", "rejected")},
        "first_rejection": {
            reason: {"records": row["records"], "records_with_raw_tokens": row["records_with_raw_tokens"],
                     "raw_tokens": row["raw_tokens"] if has_tokenizer and row["records_with_raw_tokens"] else None}
            for reason, row in sorted(rule_rows.items())
        },
        "sources": {source: dict(row) for source, row in source_rows.items()},
        "before_script": dict(before_languages), "retained_script": dict(after_languages),
        "before_turns": dict(before_turns), "retained_turns": dict(after_turns),
        "profile_signal_combinations": dict(combinations),
        "raw_body_tokens": raw_total if tokenized else None,
        "raw_tokenized_records": tokenized,
        "rejected_raw_body_tokens": dropped_total if tokenized else None,
        "retained_rendered_tokens": rendered_total if has_tokenizer else None,
        "retained_training_tokens_with_bos": rendered_total + counts["retained"] if has_tokenizer else None,
    }


def compare_cleaning(simulation, actual, inputs, source_format, tokenizer_fingerprint):
    paths = [str(Path(path).resolve()) for path in actual.get("inputs", [])]
    if (actual.get("schema") != RULE_VERSION or paths != [row["path"] for row in inputs]
            or actual.get("source_format") != source_format):
        raise ValueError("cleaning report rules, ordered input paths or source format do not match")
    counts = actual["counts"]
    hashes = actual.get("input_sha256")
    if hashes is not None and hashes != [row["sha256"] for row in inputs]:
        raise ValueError("cleaning report input SHA256 does not match")
    retained = counts.get("train", 0) + counts.get("val", 0)
    rejected = counts["input"] - retained
    simulated = simulation["counts"]
    comparison = {
        "input_identity": ("ordered paths, SHA256 and cleaner rule version" if hashes is not None else
                           "ordered paths and cleaner rule version; legacy reports have no input hashes"),
        "actual": {"input": counts["input"], "retained": retained, "rejected": rejected},
        "simulated_minus_actual": {"input": simulated["input"] - counts["input"],
                                  "retained": simulated["retained"] - retained,
                                  "rejected": simulated["rejected"] - rejected},
        "rule_deltas": {rule: simulation["first_rejection"].get(rule, {}).get("records", 0) - counts.get(rule, 0)
                        for rule in sorted(set(simulation["first_rejection"]) |
                                           (counts.keys() - {"input", "train", "val", "review", "semantic_audited"}))},
    }
    if (tokenizer_fingerprint and tokenizer_fingerprint == actual.get("tokenizer_fingerprint")
            and isinstance(actual.get("token_counts"), dict)):
        comparable = {"raw_body": simulation["raw_body_tokens"],
                      "retained_rendered": simulation["retained_rendered_tokens"]}
        comparison["token_deltas"] = {
            field: value - actual["token_counts"][field] if value is not None else None
            for field, value in comparable.items() if field in actual["token_counts"]
        }
    return comparison
