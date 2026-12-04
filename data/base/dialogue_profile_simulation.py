"""Evaluate the BASE cleaner's ordered accept/reject path without publishing data."""

from collections import Counter
import json

from data.base.prepare_base_dialogue import (
    RULE_VERSION, normalize_messages, normalized_dialogue_key, render_dialogue,
)
from nanochat.fingerprints import canonical_json_sha256


def assess(messages, reason, signals, delta, findings):
    raw_tokens = sum(
        length * count for (section, length), count in delta.items() if section == "message_tokens"
    ) if signals.tokenizer and reason is None else None
    record = {
        "reason": reason, "raw_tokens": raw_tokens,
        "before_language": next((label for section, label in delta if section == "dialogue_language"), None),
        "before_turns": next((label for section, label in delta if section == "turns"), None),
        "signals": sorted({item["category"] for item in findings if item["category"] in (
            "pii", "secret", "marketing_phrase", "traffic_prompt", "ends_with_user", "private_use",
        )}),
    }
    if reason is None:
        try:
            cleaned = normalize_messages(messages, signals.to_simplified)
            rendered_result = render_dialogue(cleaned, signals.long_message)
        except ValueError as exc:
            record["reason"] = str(exc)
        else:
            rendered, _, turns, _, _ = rendered_result
            record.update(digest=canonical_json_sha256(rendered), normalized=normalized_dialogue_key(cleaned),
                          after_language=signals.language([text for _, text in cleaned])[0], after_turns=turns,
                          rendered_tokens=len(signals.encode(rendered, ordinary=True)) if signals.tokenizer else None)
    return json.dumps(record, ensure_ascii=True)


def report(db, inputs, has_tokenizer):
    db.execute("CREATE TEMP TABLE simulated_dialogues (digest TEXT PRIMARY KEY, normalized TEXT UNIQUE)")
    counts = Counter()
    rule_rows = {}
    source_rows = {}
    before_languages, after_languages = Counter(), Counter()
    before_turns, after_turns = Counter(), Counter()
    combinations = Counter()
    raw_total = dropped_total = rendered_total = 0
    tokenized = 0
    for file_id, payload in db.execute(
        "SELECT file, simulation FROM record_index WHERE simulation IS NOT NULL ORDER BY file, cursor"
    ):
        row = json.loads(payload)
        source = inputs[file_id]["source"]
        source_counts = source_rows.setdefault(source, Counter())
        counts["input"] += 1
        source_counts["input"] += 1
        reason = row["reason"]
        if reason is None:
            representative = db.execute(
                "SELECT digest FROM simulated_dialogues WHERE digest = ? OR normalized = ? "
                "ORDER BY digest != ? LIMIT 1", (row["digest"], row["normalized"], row["digest"]),
            ).fetchone()
            if representative:
                reason = "duplicate" if representative[0] == row["digest"] else "normalized_duplicate"
            else:
                db.execute("INSERT INTO simulated_dialogues VALUES (?, ?)", (row["digest"], row["normalized"]))
        raw_tokens = row["raw_tokens"]
        if raw_tokens is not None:
            tokenized += 1
            raw_total += raw_tokens
        if row["before_language"] is not None:
            before_languages[row["before_language"]] += 1
            before_turns[row["before_turns"]] += 1
        if row["signals"]:
            combinations[" + ".join(row["signals"])] += 1
        if reason is None:
            counts["retained"] += 1
            source_counts["retained"] += 1
            rendered_total += row["rendered_tokens"] or 0
            after_languages[row["after_language"]] += 1
            after_turns[row["after_turns"]] += 1
        else:
            counts["rejected"] += 1
            source_counts["rejected"] += 1
            rule = rule_rows.setdefault(reason, Counter())
            rule["records"] += 1
            if raw_tokens is not None:
                rule["records_with_raw_tokens"] += 1
                rule["raw_tokens"] += raw_tokens
                dropped_total += raw_tokens
    return {
        "cleaner_rules": RULE_VERSION,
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
