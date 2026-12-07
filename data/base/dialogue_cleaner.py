"""Shared BASE dialogue policy, rendering, and deduplication."""
import re
from dataclasses import dataclass, replace
from itertools import groupby
from opencc import OpenCC
from data.base.dialogue_script import DialogueScript
from data.dialogue_formats import adapt_record
from nanochat.data_quality.text_cleaning import normalize_nfc_whitespace_key
from nanochat.data_quality.text_policy import BASE_DIALOGUE_POLICY
from nanochat.data_quality.text_validation import HAN, HANGUL, LANGUAGE_RULES, language_prose, validate_and_normalize_text
from nanochat.fingerprints import canonical_json_sha256

RULE_VERSION = "nanochat.base_dialogue.v4"
LANGUAGE_POLICIES = ("all", "zh_preferred", "zh_only")
ROLE_LABELS = {"system": "系统", "user": "用户", "assistant": "助手"}
REPETITION = re.compile(r"(.)(?:\1){19,}")



def adapt_dialogue(raw, source_format):
    if source_format == "auto" and isinstance(raw, dict):
        if "messages" not in raw and "conversations" not in raw:
            if "conversation" in raw:
                source_format = "wildchat"
            elif "prompt" in raw and "message_tree_id" in raw:
                source_format = "oasst"
            elif "instruction" in raw:
                source_format = "belle"
    try:
        raw = adapt_record(raw, source_format)
    except ValueError:
        raise ValueError("invalid_source_format") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("messages"), list):
        raise ValueError("invalid_structure")
    return raw["messages"]


def language_filter_options(policy):
    if policy not in LANGUAGE_POLICIES:
        raise ValueError(f"unknown BASE dialogue language policy: {policy}")
    require_han = policy == "zh_only"
    return (() if require_han else LANGUAGE_RULES), require_han



def structure_rejections(blocks, min_complete_turns, require_han):
    if blocks and blocks[0][0] != "user":
        yield "invalid_role_order"
    if len(blocks) < 2 * min_complete_turns or len(blocks) % 2:
        yield "incomplete_multi_turn"
    if require_han and not any(HAN.search(language_prose(text)) for _, block in blocks for text in block):
        yield "no_chinese_text"


def dialogue_blocks(messages):
    # Count adjacent messages of the same role as one block for validation.
    # Rendering still emits each original message separately.
    return [
        (role, tuple(text for _, text in block))
        for role, block in groupby(messages, key=lambda message: message[0])
        if role != "system"
    ]


def render_dialogue(messages, blocks, review_message_chars):
    turns = [(question, answer) for (_, question), (_, answer) in zip(blocks[::2], blocks[1::2])]
    turn_keys = [
        tuple(normalize_nfc_whitespace_key("\n".join(block)) for block in turn)
        for turn in turns
    ]
    flags = []
    if len(set(turn_keys)) < len(turn_keys):
        flags.append("repeated_turn")
    if any(question == answer for question, answer in turn_keys):
        flags.append("echoed_question")
    if any(REPETITION.search(content) for _, content in messages):
        flags.append("repeated_characters")
    if any(HANGUL.search(content) for _, content in messages):
        flags.append("contains_hangul")
    max_message_chars = max(len(content) for _, content in messages)
    if max_message_chars > review_message_chars:
        flags.append("long_message")

    text = "\n\n".join(f"{ROLE_LABELS[role]}：\n{content}" for role, content in messages)
    first_prompt = turn_keys[0][0]
    group_prompt = first_prompt.rstrip(" 。！!？?") or first_prompt
    return text, group_prompt, len(turns), max_message_chars, flags


def normalized_dialogue_key(messages):
    # Keep multiline code, indentation, and markup significant.
    return canonical_json_sha256([
        (role, content if any(marker in content for marker in ("\n", "\t", "`", "$", "<"))
         or content.startswith(" ") else normalize_nfc_whitespace_key(content))
        for role, content in messages
    ])




@dataclass(frozen=True)
class CleanResult:
    reason: str | None = None
    messages: tuple = ()
    rendered_text: str | None = None
    dialogue_id: str | None = None
    normalized_id: str | None = None
    group_prompt: str | None = None
    turns: int | None = None
    max_message_chars: int | None = None
    review_flags: tuple[str, ...] = ()
    observed_rules: frozenset[str] = frozenset()
    before_script: str | None = None
    after_script: str | None = None
    before_turns: int | None = None
    rendered_tokens: int | None = None

    @property
    def accepted(self):
        return self.reason is None


class DialogueCleaner:
    def __init__(self, *, simplified=None, ignored_rules=(), min_complete_turns=2,
                 require_han=False, review_message_chars=4096, observe=False,
                 classify_script=None, count_rendered_tokens=None, training_window=None):
        self.simplified = simplified if simplified is not None else OpenCC("t2s.json")
        self.ignored_rules = frozenset(ignored_rules)
        self.min_complete_turns = min_complete_turns
        self.require_han = require_han
        self.review_message_chars = review_message_chars
        self.observe = observe
        self.script = DialogueScript(self.simplified) if classify_script is None else None
        self.classify_script = self.script.classify_script if self.script is not None else classify_script
        self.count_rendered_tokens = count_rendered_tokens
        self.training_window = training_window
        self.text_policy = replace(
            BASE_DIALOGUE_POLICY,
            strict_chinese=observe or not self.ignored_rules.issuperset(LANGUAGE_RULES),
        )

    def clean(self, raw, source_format):
        try:
            messages = adapt_dialogue(raw, source_format)
        except ValueError as exc:
            reason = str(exc)
            return CleanResult(reason=reason, observed_rules=frozenset((reason,)))
        return self.clean_messages(messages)

    def clean_messages(self, raw_messages, *, before_script=None, before_turns=None):
        messages = []
        observed = set()
        first = None
        for index, message in enumerate(raw_messages):
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                terminal = "invalid_message"
                break
            role = message.get("role")
            if role not in ("user", "assistant") and not (index == 0 and role == "system"):
                terminal = "invalid_role_order"
                break
            result = validate_and_normalize_text(message["content"], policy=self.text_policy,
                                                 simplified=self.simplified)
            if result.normalized_text is None:
                terminal = "invalid_text"
                break
            if self.observe:
                observed.update(result.rejection_reasons)
            if first is None:
                first = next((reason for reason in result.rejection_reasons
                              if reason not in self.ignored_rules), None)
            if first is not None and not self.observe:
                terminal = first
                break
            messages.append((role, result.normalized_text))
        else:
            blocks = dialogue_blocks(messages)
            failures = structure_rejections(blocks, self.min_complete_turns, self.require_han)
            terminal = next(failures, None)
            if self.observe:
                observed.update(failures)

        metadata = {"before_script": before_script, "before_turns": before_turns}
        if terminal is not None:
            observed.add(terminal)
        first = first or terminal
        if first is not None:
            observed.add(first)
            return CleanResult(reason=first, observed_rules=frozenset(observed), **metadata)

        text, group, turns, max_chars, flags = render_dialogue(messages, blocks, self.review_message_chars)
        after_script = self.classify_script(content for _, content in messages)[0]
        tokens = self.count_rendered_tokens(text) if self.count_rendered_tokens else None
        if self.training_window is not None and tokens is not None and tokens > self.training_window:
            flags.append("over_training_window")
        return CleanResult(
            messages=tuple(messages), rendered_text=text, dialogue_id=canonical_json_sha256(text),
            normalized_id=normalized_dialogue_key(messages), group_prompt=group, turns=turns,
            max_message_chars=max_chars, review_flags=tuple(flags), observed_rules=frozenset(observed),
            after_script=after_script, rendered_tokens=tokens, **metadata,
        )


def clean_dialogue(raw, source_format, *, simplified, review_message_chars=4096, language_policy="all"):
    ignored_rules, require_han = language_filter_options(language_policy)
    result = DialogueCleaner(simplified=simplified, ignored_rules=ignored_rules,
                             require_han=require_han, review_message_chars=review_message_chars).clean(
                                 raw, source_format)
    if not result.accepted:
        raise ValueError(result.reason)
    return (result.rendered_text, result.group_prompt, result.turns,
            result.max_message_chars, list(result.review_flags))


def dialogue_group_id(seed, group_prompt):
    return canonical_json_sha256([seed, group_prompt])


@dataclass(frozen=True)
class DedupDecision:
    reason: str | None = None
    representative: str | None = None
    cross_split: bool = False
    observed_rules: frozenset[str] = frozenset()


class DialogueDedup:
    def __init__(self, db, *, exact=True, normalized=True, observe=False, temporary=False):
        self.db = db
        self.observe = observe
        self.exact = exact
        self.normalized = normalized
        self.table = "simulated_dialogues" if temporary else "documents"
        scope = "TEMP " if temporary else ""
        exact_constraint = " PRIMARY KEY" if exact else ""
        normalized_constraint = " UNIQUE" if normalized else ""
        db.execute(
            f"CREATE {scope}TABLE {self.table} (digest TEXT{exact_constraint}, "
            f"normalized TEXT{normalized_constraint}, group_id TEXT, split TEXT, row TEXT)"
        )
        if not exact:
            db.execute(f"CREATE INDEX {self.table}_exact ON {self.table}(digest)")
        if not normalized:
            db.execute(f"CREATE INDEX {self.table}_normalized ON {self.table}(normalized)")

    def add(self, digest, normalized, group, split, row=None):
        observed = set()
        if self.observe:
            exact_hit, normalized_hit = self.db.execute(
                f"SELECT EXISTS(SELECT 1 FROM {self.table} WHERE digest = ?), "
                f"EXISTS(SELECT 1 FROM {self.table} WHERE normalized = ?)", (digest, normalized),
            ).fetchone()
            if exact_hit:
                observed.add("duplicate")
            if normalized_hit:
                observed.add("normalized_duplicate")
        inserted = self.db.execute(
            f"INSERT INTO {self.table} VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (digest, normalized, group, split, row),
        )
        if inserted.rowcount:
            return DedupDecision(observed_rules=frozenset(observed))
        if self.exact and self.normalized:
            # Preserve the formal cleaner's representative lookup on conflict.
            predicate, keys = "digest = ? OR normalized = ?", (digest, normalized)
        elif self.exact:
            predicate, keys = "digest = ?", (digest,)
        else:
            predicate, keys = "normalized = ?", (normalized,)
        representative, existing_split = self.db.execute(
            f"SELECT digest, split FROM {self.table} WHERE {predicate}", keys,
        ).fetchone()
        reason = "duplicate" if self.exact and representative == digest else "normalized_duplicate"
        return DedupDecision(reason, representative, existing_split != split, frozenset(observed))

    def leak_counts(self):
        return {
            key: self.db.execute(
                f"SELECT COUNT(*) FROM (SELECT {key} FROM {self.table} GROUP BY {key} "
                "HAVING MIN(split) < MAX(split))"
            ).fetchone()[0]
            for key in ("digest", "normalized", "group_id")
        }
