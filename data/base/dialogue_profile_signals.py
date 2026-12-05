"""Per-record signals for the BASE dialogue profile."""

from collections import Counter
from functools import lru_cache
from itertools import groupby
import re
from math import sqrt
from time import perf_counter
import unicodedata

import regex
from opencc import OpenCC

from data.base.prepare_base_dialogue import CODE_SPANS, REPETITION, ROLE_LABELS, normalized_dialogue_key
from data.base.dialogue_profile_quality import (
    ngram_counts, repeat_ratio_bucket, safety_labels, text_structure,
)
from data.base.dialogue_profile_corpus import corpus_signals, is_generic_answer
from nanochat.fingerprints import canonical_json_sha256
from data.text_cleaning import escape_tokenizer_reserved_strings, normalize_nfc_whitespace_key, normalize_pretrain_text


CHARACTERS = regex.compile(
    r"(?P<han>\p{Han}+)|(?P<hiragana>\p{Hiragana}+)|(?P<katakana>\p{Katakana}+)|(?P<hangul>\p{Hangul}+)|"
    r"(?P<cyrillic>\p{Cyrillic}+)|(?P<arabic_letters>[\p{Arabic}&&\p{L}]+)|"
    r"(?P<latin>\p{Latin}+)|(?P<digits>\p{Nd}+)|(?P<whitespace>\s+)|"
    r"(?P<emoji>\p{Extended_Pictographic}+)|(?P<math_symbols>\p{Sm}+)|"
    r"(?P<cjk_punctuation>[，。！？；：、（）《》「」『』【】…]+)|"
    r"""(?P<ascii_punctuation>[!"#$%'&()*,\-./:;?@\[\]^`_{\\}]+)|"""
    r"(?P<other_numbers>\p{N})|(?P<combining_marks>\p{M})|(?P<other_letters>\p{L})|(?P<other>[\s\S])",
    regex.V1,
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
    if total:
        result.update(min=min(counter), max=max(counter), stddev=sqrt(
            sum(count * (value - result["mean"]) ** 2 for value, count in counter.items()) / total))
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
    def __init__(self, tokenizer, sequence_length, long_message, long_dialogue, *,
                 detect_language=None, token_frequencies=False, lexical_count=None, language_mix_min_share=0.15):
        self.tokenizer = tokenizer
        self.window = sequence_length
        self.long_message = long_message
        self.long_dialogue = long_dialogue
        self.detect_language = detect_language
        self.language_mix_min_share = language_mix_min_share
        self.token_frequencies = token_frequencies
        self.lexical_count = lexical_count
        self.tokenizer_seconds = 0.0
        self.to_simplified = OpenCC("t2s.json")
        self.to_traditional = OpenCC("s2t.json")
        self.cached_character_counts = lru_cache(maxsize=4096)(character_counts)
        self.cached_script_evidence = lru_cache(maxsize=4096)(self.script_evidence)
        self.cached_message = lru_cache(maxsize=4096)(self.message_features)

    def script_evidence(self, text):
        prose = CODE_SPANS.sub(" ", text)
        measure = self.cached_character_counts if len(prose) <= 512 else character_counts
        counts = measure(prose)
        script = set()
        if counts["han"] and not (counts["hiragana"] or counts["katakana"] or counts["hangul"]):
            if self.to_simplified.convert(prose) != prose:
                script.add("traditional")
            if self.to_traditional.convert(prose) != prose:
                script.add("simplified")
        return counts, script, bool(prose.strip())

    def classify_script(self, texts):
        evidence = Counter()
        script = set()
        digits = symbols = False
        for text in texts:
            measure = self.cached_script_evidence if len(text) <= 512 else self.script_evidence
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
            "kana_evidence": evidence["hiragana"] + evidence["katakana"],
            "hangul_evidence": evidence["hangul"],
            "latin_evidence": evidence["latin"],
            "other_letters": evidence["other_letters"],
            "han_evidence": evidence["han"],
            "cyrillic_evidence": evidence["cyrillic"],
            "arabic_script_evidence": evidence["arabic_letters"],
        }
        ranked = sorted(((-count, name) for name, count in families.items() if count))
        primary = ranked[0][1] if ranked else "unknown"
        if len(ranked) > 1:
            labels = {name for _, name in ranked}
            label = "han_latin_mixed" if labels == {"han_evidence", "latin_evidence"} else "+".join(sorted(labels))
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
        token_ids = tuple(self.encode(content, ordinary=True)) if self.tokenizer else None
        tokens = len(token_ids) if token_ids is not None else None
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
        buckets = {name: repeat_ratio_bucket(value, len(content))
                   for name, value in numerators.items()}
        structure, repetition = text_structure(content, parts)
        buckets.update(repetition)
        ngrams = ngram_counts(key, "character_ngram", range(2, 6))
        if token_ids is not None:
            ngrams.update(ngram_counts(token_ids, "token_ngram", range(2, 5)))
        for name, (positions, repeated) in ngrams.items():
            buckets[name] = repeat_ratio_bucket(repeated, positions)
            structure["ngram_positions", name] += positions
            structure["ngram_repeated_positions", name] += repeated
            structure["ngram_eligible_messages", name] += int(positions > 0)
        findings = safety_labels(content)
        for category, severity, label in findings:
            flags.add(f"safety:{category}:{severity}:{label}")
        languages = Counter()
        if self.detect_language:
            prose = CODE_SPANS.sub(" ", content)
            predictions = {}
            paragraph_characters = Counter()
            for scope, pieces in (("message", [prose]), ("paragraph", paragraphs(prose))):
                for piece in pieces:
                    piece = piece.strip()
                    if piece not in predictions:
                        predictions[piece] = self.detect_language(piece)
                    language, score = predictions[piece]
                    languages[scope + "_detected_languages", language] += 1
                    if scope == "paragraph":
                        paragraph_characters[language] += len(piece)
                        languages["paragraph_detected_language_characters", language] += len(piece)
                    bucket = min(int(score * 10), 10) if score is not None else "unscored"
                    languages[scope + "_language_confidence_decile", bucket] += 1
                    if scope == "message" and language == "unknown" and score is not None:
                        flags.add("language_id_low_confidence")
            languages["message_detected_language_groups", self.language_group(paragraph_characters)] += 1
        frequencies = Counter(token_ids) if self.token_frequencies else {}
        corpus_counts, han, corpus_flags = corpus_signals(content, self.to_simplified)
        flags.update(corpus_flags)
        structure.update({("corpus_characters", name): count for name, count in corpus_counts.items()})
        structure.update({("han_frequency", char): count for char, count in han.items()})
        if self.lexical_count:
            structure.update(self.lexical_count(content))
        return (composition, tokens, key, flags, content_types, fingerprints, buckets,
                structure, languages, frequencies, is_generic_answer(content))

    def encode(self, text, *, ordinary=False):
        started = perf_counter()
        encode = self.tokenizer.encode_ordinary if ordinary else self.tokenizer.encode
        tokens = encode(text)
        self.tokenizer_seconds += perf_counter() - started
        return tokens

    def language_group(self, counts):
        total = sum(counts.values())
        labels = [label for label, size in sorted(counts.items())
                  if label != "unknown" and size and size >= total * self.language_mix_min_share]
        return "+".join(labels) if labels else "unknown"

    @staticmethod
    def add_script(metrics, scope, script, chars, tokens):
        label, primary, auxiliary, han_style = script
        for key, labels in (("script", [label]), ("primary_script", [primary]),
                            ("auxiliary_script", auxiliary), ("han_style", [han_style])):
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
        paragraph_languages = Counter()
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
                sequence.append((None, None, 0))
            else:
                size = len(content)
                measure = self.cached_message if size <= 512 else self.message_features
                (composition, tokens, key, detected, content_types, fingerprints, buckets,
                 structure, languages, frequencies, generic_answer) = measure(content)
                metrics.update(structure)
                metrics.update(languages)
                paragraph_languages.update({label: count for (section, label), count in languages.items()
                                            if section == "paragraph_detected_language_characters"})
                role_label = role if valid_role else "invalid"
                metrics["role_text_messages", role_label] += 1
                metrics["role_characters", role_label] += size
                if not key:
                    metrics["role_empty_messages", role_label] += 1
                for name, bucket in buckets.items():
                    metrics[f"quality_bucket_{name}_messages", bucket] += 1
                    metrics[f"quality_bucket_{name}_characters", bucket] += size
                    if tokens is not None:
                        metrics[f"quality_bucket_{name}_tokens", bucket] += tokens
                    if name in ("character_ngram_3", "repeated_line_characters") and bucket != "undefined":
                        metrics["rank_length_vs_" + name, f"{size.bit_length()},{bucket}"] += 1
                for category, value in composition.items():
                    metrics["characters", category] += value
                if tokens is not None:
                    all_tokens += tokens
                    metrics["message_tokens", tokens] += 1
                    metrics["role_tokens", role_label] += tokens
                if role == "assistant" and generic_answer:
                    flags.add("generic_reply_phrase")
                    metrics["generic_replies", "messages"] += 1
                    metrics["generic_replies", "characters"] += size
                    if tokens is not None:
                        metrics["generic_replies", "tokens"] += tokens
                script = self.classify_script([content])
                detected_language = next((label for section, label in languages
                                          if section == "message_detected_languages"), None)
                for token, frequency in frequencies.items():
                    metrics["token_id_frequency", token] += frequency
                    metrics["token_id_by_role_" + role_label, token] += frequency
                    metrics["token_id_by_script_" + script[0], token] += frequency
                    if detected_language is not None:
                        metrics["token_id_by_language_" + detected_language, token] += frequency
                all_characters += size
                self.add_script(metrics, "message", script, size, tokens)
                metrics["message_characters", size] += 1
                metrics["counts", "text_messages"] += 1
                texts.append(content)
                sequence.append((role if valid_role else None, key, size))
                duplicate_keys.extend(fingerprints)
                flags.update(detected)
                safety = [name.split(":", 3) for name in detected if name.startswith("safety:")]
                for category in {item[1] for item in safety}:
                    metrics["safety_message_categories", category] += 1
                for severity in {item[2] for item in safety}:
                    metrics["safety_message_severities", severity] += 1
                for name in content_types:
                    metrics["content_types", name] += 1
                    if tokens is not None:
                        metrics["content_type_tokens", name] += tokens
                normalized.append((role, content))
            for name in sorted(flags):
                flag(name, "message", index)

        blocks = [(role, tuple((key, size) for _, key, size in block))
                  for role, block in groupby(sequence, key=lambda item: item[0])]
        if blocks and blocks[0][0] == "system":
            blocks.pop(0)
        previous_answer = None
        for index, (role, first) in enumerate(blocks):
            if role != "user" or not any(key for key, _ in first):
                continue
            metrics["qa_counts", "nonempty_user_blocks"] += 1
            following, second = blocks[index + 1] if index + 1 < len(blocks) else (None, ())
            first_keys = tuple(key for key, _ in first)
            second_keys = tuple(key for key, _ in second)
            if following == "assistant" and any(second_keys):
                metrics["qa_counts", "answered_user_blocks"] += 1
                question_chars = sum(size for _, size in first)
                answer_chars = sum(size for _, size in second)
                metrics["question_characters", question_chars] += 1
                metrics["answer_characters", answer_chars] += 1
                metrics["answer_question_ratio_percent", 100 * answer_chars // question_chars] += 1
            else:
                metrics["qa_counts", "unanswered_user_blocks"] += 1
            if following == "assistant" and all(first_keys) and all(second_keys):
                question = canonical_json_sha256("\n".join(first_keys))
                answer = canonical_json_sha256("\n".join(second_keys))
                pairs.append((question, answer))
                if previous_answer == answer:
                    metrics["qa_counts", "consecutive_repeated_answer_blocks"] += 1
                    dialogue_flags.add("repeated_answer_on_next_turn")
                previous_answer = answer
                if first_keys == second_keys:
                    dialogue_flags.add("echoed_question")
            else:
                previous_answer = None
        for (role, first, _), (following, second, _) in zip(sequence, sequence[1:]):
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
        keys = [key for _, key, _ in sequence if key]
        if len(set(keys)) < len(keys):
            dialogue_flags.add("repeated_message")
        if all_characters > self.long_dialogue:
            dialogue_flags.add("long_dialogue")
        metrics["turns", len(pairs)] += 1
        metrics["dialogue_characters", all_characters] += 1
        metrics["dialogue_messages", len(messages)] += 1
        if self.detect_language:
            group = self.language_group(paragraph_languages)
            metrics["dialogue_detected_language_groups", group] += 1
        self.add_script(metrics, "dialogue", self.classify_script(texts), all_characters,
                          all_tokens if self.tokenizer else None)
        if self.tokenizer:
            metrics["dialogue_content_tokens", all_tokens] += 1
            try:
                rendered = "\n\n".join(f"{ROLE_LABELS[role]}：\n{normalize_pretrain_text(content)}"
                                       for role, content in normalized) if can_render else None
            except ValueError:
                rendered = None
            if rendered is not None:
                length = len(self.encode(rendered))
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
