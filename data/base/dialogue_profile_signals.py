"""Per-record signals for the BASE dialogue profile."""

from collections import Counter
from functools import lru_cache
from itertools import groupby
import re
from time import perf_counter
import unicodedata

import regex
from opencc import OpenCC

from data.base.prepare_base_dialogue import CODE_SPANS, REPETITION, ROLE_LABELS, normalized_dialogue_key
from nanochat.fingerprints import canonical_json_sha256
from nanochat.text import escape_tokenizer_reserved_strings, normalize_nfc_whitespace_key, normalize_pretrain_text


CHARACTERS = regex.compile(
    r"(?P<han>\p{Han}+)|(?P<kana>[\p{Hiragana}\p{Katakana}]+)|(?P<hangul>\p{Hangul}+)|"
    r"(?P<latin>\p{Latin}+)|(?P<digits>\p{Nd}+)|(?P<whitespace>\s+)|"
    r"(?P<emoji>\p{Extended_Pictographic}+)|(?P<math_symbols>\p{Sm}+)|"
    r"(?P<cjk_punctuation>[，。！？；：、（）《》「」『』【】…]+)|"
    r"""(?P<ascii_punctuation>[!"#$%'&()*,\-./:;?@\[\]^`_{\\}]+)|"""
    r"(?P<other_letters>\p{L})|(?P<other>[\s\S])"
)
PATTERNS = {
    "repeated_punctuation": regex.compile(r"(\p{P})\1{3,}"),
    "url": re.compile(r"https?://\S+", re.I),
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.I),
    "markdown": re.compile(r"(?m)^\s{0,3}(?:#{1,6} |[-*] |> )|\[[^\]\n]+\]\([^)]+\)|\x60[^\n]+\x60"),
    "code": re.compile(r"(?m)^\s*(?:\x60{3}|~~~|(?:def|class|import|function)\s+[A-Za-z_])"),
    "math": re.compile(r"\\[(\[]|\\(?:frac|sqrt|sum)\b|\$[^$\n]+\$|\d\s*[=+×÷^]\s*\d"),
    "markup": re.compile(r"</?[A-Za-z][\w:-]*(?:\s[^<>]*)?/?>"),
}


def paragraphs(text):
    return [key for part in re.split(r"\n[ \t]*\n", text)
            if (key := normalize_nfc_whitespace_key(part))]


def character_counts(text):
    counts = Counter()
    for match in CHARACTERS.finditer(text):
        counts[match.lastgroup] += match.end() - match.start()
    return counts


def histogram(counter):
    total = sum(counter.values())
    weighted = sum(length * count for length, count in counter.items())
    result = {"count": total, "total": weighted, "mean": weighted / total if total else None,
              "histogram": dict(sorted(counter.items()))}
    quantiles = iter((50, 90, 95, 99))
    current = next(quantiles, None)
    cumulative = 0
    for length, count in sorted(counter.items()):
        cumulative += count
        while current is not None and cumulative * 100 >= total * current:
            result[f"p{current}"] = length
            current = next(quantiles, None)
    return result


class Signals:
    def __init__(self, tokenizer, sequence_length, long_message, long_dialogue):
        self.tokenizer = tokenizer
        self.window = sequence_length
        self.long_message = long_message
        self.long_dialogue = long_dialogue
        self.tokenizer_seconds = 0.0
        self.to_simplified = OpenCC("t2s.json")
        self.to_traditional = OpenCC("s2t.json")
        self.cached_character_counts = lru_cache(maxsize=4096)(character_counts)
        self.cached_language_evidence = lru_cache(maxsize=4096)(self.language_evidence)
        self.cached_message = lru_cache(maxsize=4096)(self.message_features)

    def language_evidence(self, text):
        prose = CODE_SPANS.sub(" ", text)
        measure = self.cached_character_counts if len(prose) <= 512 else character_counts
        counts = measure(prose)
        script = set()
        if counts["han"] and not counts["kana"] and not counts["hangul"]:
            if self.to_simplified.convert(prose) != prose:
                script.add("traditional")
            if self.to_traditional.convert(prose) != prose:
                script.add("simplified")
        return counts, script, bool(prose.strip())

    def language(self, texts):
        evidence = Counter()
        script = set()
        digits = symbols = False
        for text in texts:
            measure = self.cached_language_evidence if len(text) <= 512 else self.language_evidence
            counts, directions, nonempty = measure(text)
            evidence.update(counts)
            script.update(directions)
            digits |= bool(counts["digits"])
            symbols |= nonempty
        if len(script) == 2:
            han_style = "mixed"
        else:
            han_style = next(iter(script), "unknown")
        families = {
            "japanese_evidence": evidence["kana"],
            "korean_evidence": evidence["hangul"],
            "latin_evidence": evidence["latin"],
            "other_letters": evidence["other_letters"],
        }
        if not (evidence["kana"] or evidence["hangul"]):
            families["han_" + han_style] = evidence["han"]
        ranked = sorted(((-count, name) for name, count in families.items() if count))
        primary = ranked[0][1] if ranked else "unknown"
        if evidence["han"] and evidence["latin"] and not (evidence["kana"] or evidence["hangul"]):
            label = "han_latin_mixed"
        elif ranked:
            label = primary
        elif digits and not any(evidence[k] for k in ("emoji", "math_symbols", "other",
                                                      "cjk_punctuation", "ascii_punctuation")):
            label = "digits_only"
        else:
            label = "symbols_only" if symbols else "unknown"
        return label, primary, [name for _, name in ranked[1:]], han_style

    def message_features(self, content):
        measure = self.cached_character_counts if len(content) <= 512 else character_counts
        composition = measure(content)
        tokens = self.encoded_length(content, ordinary=True) if self.tokenizer else None
        key = normalize_nfc_whitespace_key(content)
        parts = paragraphs(content)
        detected = {name for name, pattern in PATTERNS.items() if pattern.search(content)}
        checks = {
            "empty": not content.strip(),
            "short": 0 < len(content.strip()) <= 5,
            "long_message": len(content) > self.long_message,
            "replacement_character": "\ufffd" in content,
            "bom": "\ufeff" in content,
            "illegal_control": any(unicodedata.category(c) in ("Cc", "Cs")
                                   for c in content if c not in "\t\r\n"),
            "repeated_characters": bool(REPETITION.search(content)),
            "digit_dense": bool(content and composition["digits"] / len(content) >= 0.5),
            "emoji": bool(composition["emoji"]),
            "reserved_token_spelling": escape_tokenizer_reserved_strings(content) != content,
            "repeated_paragraph": len(set(parts)) < len(parts),
        }
        flags = detected | {name for name, present in checks.items() if present}
        content_types = (detected & {"code", "math", "markdown", "markup"}) or {"other"}
        fingerprints = [("message", canonical_json_sha256(key), "")]
        fingerprints.extend(("paragraph", canonical_json_sha256(part), "") for part in parts)
        lines = content.splitlines()
        seen = set()
        repeated_chars = 0
        for line in lines:
            if line and line in seen:
                repeated_chars += len(line)
            seen.add(line)
        numerators = {
            "whitespace": composition["whitespace"], "digits": composition["digits"],
            "punctuation": sum(unicodedata.category(char).startswith("P") for char in content),
            "repeated_line_characters": repeated_chars,
        }
        buckets = {name: str(min(100, 10 * (10 * value // len(content)))) if content else "undefined"
                   for name, value in numerators.items()}
        return composition, tokens, key, flags, content_types, fingerprints, buckets

    def encoded_length(self, text, *, ordinary=False):
        started = perf_counter()
        encode = self.tokenizer.encode_ordinary if ordinary else self.tokenizer.encode
        length = len(encode(text))
        self.tokenizer_seconds += perf_counter() - started
        return length

    @staticmethod
    def add_language(metrics, scope, language, chars, tokens):
        label, primary, auxiliary, han_style = language
        for key, labels in (("language", [label]), ("primary", [primary]),
                            ("auxiliary", auxiliary), ("han_style", [han_style])):
            for name in labels:
                metrics[scope + "_" + key, name] += 1
                metrics[scope + "_" + key + "_characters", name] += chars
                if tokens is not None:
                    metrics[scope + "_" + key + "_tokens", name] += tokens

    def inspect(self, messages, metrics, flag):
        metrics["counts", "dialogues"] += 1
        metrics["counts", "messages"] += len(messages)
        normalized = []
        texts = []
        sequence = []
        pairs = []
        duplicate_keys = []
        can_render = bool(messages)
        all_tokens = 0
        all_characters = 0
        dialogue_flags = set()
        if not messages:
            dialogue_flags.add("empty_dialogue")
        for index, message in enumerate(messages, 1):
            role = message.get("role") if isinstance(message, dict) else None
            valid_role = role in ("system", "user", "assistant", "tool")
            metrics["roles", role if valid_role else "invalid"] += 1
            valid_role_order = role in ("user", "assistant") or (role == "system" and index == 1)
            content = message.get("content") if isinstance(message, dict) else None
            flags = set()
            if not valid_role:
                flags.add("invalid_role")
            elif not valid_role_order:
                flags.add("tool_role" if role == "tool" else "misplaced_system")
            if isinstance(message, dict) and message.get("tool_calls"):
                flags.add("tool_calls")
            if not valid_role_order or "tool_calls" in flags:
                can_render = False
            if not isinstance(content, str):
                flags.add("invalid_message_content")
                can_render = False
                sequence.append((None, None))
            else:
                size = len(content)
                measure = self.cached_message if size <= 512 else self.message_features
                composition, tokens, key, detected, content_types, fingerprints, buckets = measure(content)
                for name, bucket in buckets.items():
                    metrics[f"quality_bucket_{name}_messages", bucket] += 1
                    metrics[f"quality_bucket_{name}_characters", bucket] += size
                    if tokens is not None:
                        metrics[f"quality_bucket_{name}_tokens", bucket] += tokens
                for category, value in composition.items():
                    metrics["characters", category] += value
                if tokens is not None:
                    all_tokens += tokens
                    metrics["message_tokens", tokens] += 1
                all_characters += size
                self.add_language(metrics, "message", self.language([content]), size, tokens)
                metrics["message_characters", size] += 1
                metrics["counts", "text_messages"] += 1
                texts.append(content)
                sequence.append((role if valid_role else None, key))
                duplicate_keys.extend(fingerprints)
                flags.update(detected)
                for name in content_types:
                    metrics["content_types", name] += 1
                    if tokens is not None:
                        metrics["content_type_tokens", name] += tokens
                normalized.append((role, content))
            for name in sorted(flags):
                flag(name, "message", index)

        blocks = [(role, tuple(key for _, key in block))
                  for role, block in groupby(sequence, key=lambda item: item[0])]
        if blocks and blocks[0][0] == "system":
            blocks.pop(0)
        for (role, first), (following, second) in zip(blocks, blocks[1:]):
            if role == "user" and following == "assistant" and all(first) and all(second):
                question = canonical_json_sha256("\n".join(first))
                answer = canonical_json_sha256("\n".join(second))
                pairs.append((question, answer))
                if first == second:
                    dialogue_flags.add("echoed_question")
        for (role, first), (following, second) in zip(sequence, sequence[1:]):
            if role in ("user", "assistant") and role == following:
                metrics["counts", "consecutive_same_role_transitions"] += 1
                if first and first == second:
                    dialogue_flags.add("consecutive_repeated_" + role)
        if blocks and blocks[-1][0] == "user":
            dialogue_flags.add("ends_with_user")
        if blocks and all(role == "assistant" for role, _ in blocks):
            dialogue_flags.add("only_assistant")
        if blocks and blocks[0][0] == "assistant":
            dialogue_flags.add("starts_with_assistant")
        if len(set(pairs)) < len(pairs):
            dialogue_flags.add("repeated_turn")
        keys = [key for _, key in sequence if key]
        if len(set(keys)) < len(keys):
            dialogue_flags.add("repeated_message")
        if all_characters > self.long_dialogue:
            dialogue_flags.add("long_dialogue")
        metrics["turns", len(pairs)] += 1
        metrics["dialogue_characters", all_characters] += 1
        metrics["dialogue_messages", len(messages)] += 1
        self.add_language(metrics, "dialogue", self.language(texts), all_characters,
                          all_tokens if self.tokenizer else None)
        if self.tokenizer:
            metrics["dialogue_content_tokens", all_tokens] += 1
            try:
                rendered = "\n\n".join(f"{ROLE_LABELS[role]}：\n{normalize_pretrain_text(content)}"
                                       for role, content in normalized) if can_render else None
            except ValueError:
                rendered = None
            if rendered is not None:
                length = self.encoded_length(rendered)
                metrics["counts", "rendered_characters"] += len(rendered)
                metrics["dialogue_rendered_tokens", length] += 1
                if self.window and length + 1 > self.window:
                    dialogue_flags.add("rendered_over_window")
        for name in sorted(dialogue_flags):
            flag(name, "dialogue")
        if messages and len(normalized) == len(messages) and all(role in (*ROLE_LABELS, "tool")
                                                                 for role, _ in normalized):
            duplicate_keys.append(("normalized", normalized_dialogue_key(normalized), ""))
        duplicate_keys.extend(("question_answer", question, answer) for question, answer in pairs)
        return duplicate_keys
