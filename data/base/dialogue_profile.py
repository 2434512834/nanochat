"""Profile BASE dialogue without changing the source files."""

import argparse
from collections import Counter
from pathlib import Path

import regex
from opencc import OpenCC

from nanochat.data_quality.data_safety import scan_text_safety
from nanochat.report_artifacts import atomic_write_json


SCRIPTS = {
    name: regex.compile(pattern)
    for name, pattern in {
        "han": r"\p{Script=Han}",
        "latin": r"\p{Script=Latin}",
        "kana": r"[\p{Hiragana}\p{Katakana}]",
        "hangul": r"\p{Hangul}",
        "digits": r"\p{Nd}",
        "whitespace": r"\s",
        "punctuation": r"\p{P}",
        "math_symbols": r"\p{Sm}",
        "emoji": r"\p{Extended_Pictographic}",
        "controls": r"\p{Cc}",
    }.items()
}


class DialogueProfile:
    def __init__(self, tokenizer=None, window=None, *, simplified=None, traditional=None):
        self.tokenizer = tokenizer
        self.window = window
        self.to_simplified = simplified if simplified is not None else OpenCC("t2s.json")
        self.to_traditional = traditional if traditional is not None else OpenCC("s2t.json")
        self.counts = Counter()
        self.roles = Counter()
        self.languages = Counter()
        self.characters = Counter()
        self.quality = Counter()
        self.lengths = Counter()
        self.language_characters = Counter()
        self.language_tokens = Counter()
        self.turns = Counter()

    def add(self, messages, *, text=None, rendered_tokens=None):
        self.counts["dialogues"] += 1
        roles = []
        contents = []
        for message in messages:
            self.counts["messages"] += 1
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                self.quality["invalid_message"] += 1
                continue
            role = message.get("role")
            role = role if role in ("system", "user", "assistant") else "invalid"
            self.roles[role] += 1
            roles.append(role)
            content = message["content"]
            contents.append(content)
            composition = {name: len(pattern.findall(content)) for name, pattern in SCRIPTS.items()}
            self.characters.update(composition)
            language = self.classify(content, composition)
            self.languages[language] += 1
            self.language_characters[language] += len(content)
            if self.tokenizer is not None:
                self.language_tokens[language] += len(self.tokenizer.encode_ordinary(content))
            for key, present in {
                "empty": not content.strip(),
                "replacement_character": "\ufffd" in content,
                "bom": "\ufeff" in content,
                "code_fence": "```" in content or "~~~" in content,
                "url": "https://" in content or "http://" in content,
            }.items():
                self.quality[key] += int(present)
            self.quality.update({finding.label for finding in scan_text_safety(content)})
        self.counts["characters"] += sum(map(len, contents))
        self.quality["consecutive_same_role"] += sum(a == b for a, b in zip(roles, roles[1:]))
        completed = sum(a == "user" and b == "assistant" for a, b in zip(roles, roles[1:]))
        self.turns[completed] += 1
        if self.tokenizer is not None:
            if rendered_tokens is None:
                rendered_tokens = len(self.tokenizer.encode_ordinary(text if text is not None else "\n\n".join(contents)))
            self.lengths[rendered_tokens] += 1

    def classify(self, text, counts):
        if counts["kana"]:
            return "kana_present"
        if counts["hangul"]:
            return "hangul_present"
        if counts["han"]:
            if self.to_simplified.convert(text) != text:
                return "mixed_script_evidence" if self.to_traditional.convert(text) != text else "traditional_evidence"
            if counts["latin"]:
                return "han_with_latin"
            return "simplified_evidence" if self.to_traditional.convert(text) != text else "shared_han"
        if counts["latin"]:
            return "latin_present"
        if any(char.isalpha() for char in text):
            return "other_letters"
        if text.strip().isdecimal():
            return "digits_only"
        return "symbols_or_empty"

    def report(self):
        lengths = sorted(self.lengths.items())
        token_stats = None
        if self.tokenizer is not None:
            documents = sum(self.lengths.values())
            total = sum(length * count for length, count in lengths)
            token_stats = {"total": total, "mean": total / documents if documents else 0,
                           "max": max(self.lengths, default=0)}
            for percentile in (50, 90, 95, 99):
                rank = (documents * percentile + 99) // 100
                cumulative = 0
                for length, count in lengths:
                    cumulative += count
                    if cumulative >= rank:
                        token_stats[f"p{percentile}"] = length
                        break
            if self.window is not None:
                token_stats["window"] = self.window
                token_stats["over_window"] = sum(count for length, count in lengths if length > self.window)
        return {
            "counts": dict(self.counts), "roles": dict(self.roles), "language_messages": dict(self.languages),
            "language_characters": dict(self.language_characters), "message_tokens_by_language": dict(self.language_tokens),
            "characters": dict(self.characters), "quality": dict(self.quality),
            "user_to_assistant_transitions": dict(self.turns), "dialogue_tokens": token_stats,
        }


def main(argv=None):
    from data.base.prepare_base_dialogue import adapt_dialogue, iter_records

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-format", choices=("auto", "lccc", "belle"), default="auto")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--training-window", type=int)
    args = parser.parse_args(argv)
    if args.training_window is not None and (args.training_window <= 0 or not args.tokenizer_dir):
        parser.error("--training-window requires a positive value and --tokenizer-dir")
    tokenizer = None
    if args.tokenizer_dir:
        from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

        tokenizer, _ = load_tokenizer_from_dir(args.tokenizer_dir)
    reports = []
    for path in args.input:
        profile = DialogueProfile(tokenizer, args.training_window)
        for _, _, raw, reason in iter_records(path.resolve()):
            if reason is None:
                try:
                    messages = adapt_dialogue(raw, args.source_format)
                except ValueError as exc:
                    profile.quality[str(exc)] += 1
                else:
                    profile.add(messages)
            else:
                profile.quality[reason] += 1
        reports.append({"source": str(path.resolve()), **profile.report()})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "profile.json", {"sources": reports}, pretty=True)


if __name__ == "__main__":
    main()
