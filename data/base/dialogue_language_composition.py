"""Message coverage for the BASE audit, independent of its script classification."""

from collections import Counter
from functools import lru_cache
from itertools import groupby
import json
import re

import regex

from nanochat.data_quality.text_validation import HANGUL, KANA, language_prose


ROLES = ("user", "assistant", "system")
LANGUAGES = (
    "simplified_chinese", "traditional_chinese", "mixed_chinese_script", "unknown_chinese_script",
    "english", "japanese", "korean", "other_language", "multilingual", "unknown_language",
    "no_natural_language",
)
DETECTOR_REQUIRED = frozenset(("english", "other_language", "multilingual", "unknown_language"))
LANGUAGE_COLUMNS = tuple(f"{name}_{unit}" for name in LANGUAGES for unit in ("count", "ratio"))
OTHER_NAMES = dict(zip(
    "af ar bg bn ca cs cy da de el es et fa fi fr gu he hi hr hu id it kn lt lv mk ml mr ne nl no pa pl pt ro ru sk sl so sq sv sw ta te th tl tr uk ur vi".split(),
    ("Afrikaans Arabic Bulgarian Bengali Catalan Czech Welsh Danish German Greek Spanish Estonian Persian "
     "Finnish French Gujarati Hebrew Hindi Croatian Hungarian Indonesian Italian Kannada Lithuanian Latvian "
     "Macedonian Malayalam Marathi Nepali Dutch Norwegian Punjabi Polish Portuguese Romanian Russian Slovak "
     "Slovenian Somali Albanian Swedish Swahili Tamil Telugu Thai Tagalog Turkish Ukrainian Urdu Vietnamese").split(),
    strict=True,
))

URL = re.compile(r"(?i)(?:https?://|ftp://|www\.)[^\s<>\u3000-\u303f\uff00-\uffef]+")
# Limit bare code and formula exclusions to lines with recognizable syntax.
NON_PROSE_LINE = re.compile(
    r"(?m)^[^\S\n]*(?:"
    r"(?:def|class|function|fn)\s+\w+\s*(?:\([^\n]*\)\s*(?:->[^\n:{]+)?\s*[:{][^\n]*|:\s*)"
    r"|(?:from[ \t]+[\w.]+[ \t]+)?import[ \t]+[\w.*]+"
    r"(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*[\w.]+(?:[ \t]+as[ \t]+\w+)?)*"
    r"|(?:(?:const|let|var)\s+)?[A-Za-z_]\w*\s*(?:=|:=)\s*[^\n]+"
    r"|[A-Za-z_]\w*(?:\.\w+)*\([^\n]*\)[ \t]*;?"
    r"|(?i:SELECT[ \t]+[^\n]+?[ \t]+FROM\b|SELECT[ \t]+\d+[ \t]*(?=;|$)|INSERT[ \t]+INTO\b"
    r"|CREATE[ \t]+TABLE\b|UPDATE[ \t]+\S+[ \t]+SET\b|DELETE[ \t]+FROM\b)[^\n]*"
    r"|\\(?:frac|sqrt|sum|int|begin)\b[^\n]*"
    r"|[\dA-Za-z \t.()+*/^×÷−-]+[=≤≥][\dA-Za-z \t.()+*/^×÷−-]+"
    r")[ \t]*$"
)
CODE_BLOCK = re.compile(
    r"(?m)^[ \t]*(?:(?:async[ \t]+)?def[ \t]+\w+\([^\n]*\)[^\n]*:|"
    r"class[ \t]+\w+[^\n]*:|for[ \t]+\w+[ \t]+in[ \t]+[^\n]+:)[ \t]*\n"
    r"(?:[ \t]+[^\n]*\n?|[ \t]*\n)+"
)
SQL_QUERY = re.compile(
    r"(?is)\s*SELECT\s+.+?\s+FROM\s+[\w.]+"
    r"(?:\s+(?:WHERE|(?:LEFT\s+|INNER\s+)?JOIN|GROUP\s+BY|ORDER\s+BY|LIMIT|HAVING|UNION)\s+.+)?"
    r"\s*;?\s*"
)
BARE_FORMULA = regex.compile(
    r"(?m)^[ \t]*\(?(?:\d+(?:\.\d+)?|[\p{Latin}\p{Greek}])\)?"
    r"(?:[ \t]*[-+*/^=×÷−≤≥][ \t]*\(?(?:\d+(?:\.\d+)?|[\p{Latin}\p{Greek}])\)?)+[ \t]*$"
)
CLAUSE = regex.compile(
    r"[\n\r。！？；，;]+|[.!?]+(?=\s|$)|(?<=[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]),"
    r"|,(?=[ \t]*[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}])"
    r"|(?<=[\p{Han}\p{Hiragana}\p{Katakana}])[ \t]+(?=\p{Hangul})"
    r"|(?<=\p{Hangul})[ \t]+(?=[\p{Han}\p{Hiragana}\p{Katakana}])"
)
WORDS = regex.compile(
    r"(?P<cjk>[[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]&&\p{L}]+)"
    r"|(?P<latin>(?:[\p{Latin}&&\p{L}]\p{M}*)+)"
    r"|(?P<cyrillic>(?:[\p{Cyrillic}&&\p{L}]\p{M}*)+)"
    r"|(?P<arabic>(?:[\p{Arabic}&&\p{L}]\p{M}*)+)"
    r"|(?P<other>(?:[\p{L}--[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}\p{Latin}\p{Cyrillic}\p{Arabic}]]\p{M}*)+)",
    regex.V1,
)
NON_LEXICAL = regex.compile(r"[\p{Default_Ignorable_Code_Point}&&\p{L}]", regex.V1)
CODE_KEYS = {"en": "english", "ja": "japanese", "ko": "korean"}


def short_cache(function):
    cached = lru_cache(maxsize=4096)(function)

    def measure(text):
        return (cached if len(text) <= 512 else function)(text)

    return measure


def composition_prose(content):
    prose = NON_LEXICAL.sub("", language_prose(content)).replace("\r\n", "\n")
    stripped = prose.strip()
    if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
        try:
            json.loads(stripped)
        except (ValueError, RecursionError):
            pass
        else:
            return ""
    if stripped[:6].casefold() == "select" and SQL_QUERY.fullmatch(stripped):
        return ""
    prose = CODE_BLOCK.sub(" ", URL.sub(" ", prose))
    return BARE_FORMULA.sub(" ", NON_PROSE_LINE.sub(" ", prose))


class LanguageComposition:
    def __init__(self, script, detect, minimum_share):
        self.script = script
        self.detect = detect
        self.minimum_share = minimum_share
        self.message = short_cache(self.message)

    def message(self, content):
        prose = composition_prose(content)
        natural = False
        letters = Counter()
        han_styles = set()
        for clause in CLAUSE.split(prose):
            words = list(WORDS.finditer(clause))
            has_cjk = any(word.lastgroup == "cjk" for word in words)
            for script, run in groupby(words, key=lambda word: word.lastgroup):
                words_in_run = list(run)
                natural = True
                piece = clause[words_in_run[0].start():words_in_run[-1].end()]
                size = sum(char.isalpha() for char in piece)
                if script == "cjk":
                    if KANA.search(piece):
                        code = "ja"
                    elif HANGUL.search(piece):
                        code = "ko"
                    else:
                        code = "zh"
                        evidence = (self.script.cached_script_evidence if len(piece) <= 512
                                    else self.script.script_evidence)
                        han_styles.update(evidence(piece)[1])
                else:
                    # A term between CJK words supplies no independent language evidence.
                    if (script == "latin" and has_cjk
                            and (len(words_in_run) == 1 or all(word[0].isupper() for word in words_in_run))):
                        continue
                    code = self.detect(piece)[0] if self.detect else "unknown"
                    if code in ("zh-cn", "zh-tw"):
                        code = "unknown"
                letters[code] += size
        if not natural:
            return frozenset(("no_natural_language",)), frozenset()

        codes = letters.keys() - {"unknown", "zh"}
        other = codes - CODE_KEYS.keys()
        labels = {CODE_KEYS[code] for code in codes & CODE_KEYS.keys()}
        if other:
            labels.add("other_language")
        if letters["zh"]:
            labels.update(f"{style}_chinese" for style in han_styles)
            if len(han_styles) == 2:
                labels.add("mixed_chinese_script")
            elif not han_styles:
                labels.add("unknown_chinese_script")
        minimum = sum(letters.values()) * self.minimum_share
        if sum(size >= minimum for code, size in letters.items() if code != "unknown" and size) >= 2:
            labels.add("multilingual")
        if not labels:
            labels.add("unknown_language")
        return frozenset(labels), frozenset(other)

    def dialogue(self, messages):
        by_role = {role: Counter() for role in ROLES}
        for message in messages:
            if not isinstance(message, dict):
                continue
            role, content = message.get("role"), message.get("content")
            if role not in ROLES or not isinstance(content, str) or not content.strip():
                continue
            labels, codes = self.message(content)
            counts = by_role[role]
            counts["valid_messages"] += 1
            counts.update(labels)
            counts.update(f"code:{code}" for code in codes)
        return by_role


def coverage(counts, enabled):
    total = counts.get("valid_messages", 0)
    result = {"valid_messages": total}
    for name in LANGUAGES:
        count = counts.get(name, 0) if enabled or name not in DETECTOR_REQUIRED else None
        result[f"{name}_count"] = count
        result[f"{name}_ratio"] = count / total if count is not None and total else None
    result["other_language_codes"] = {
        code: {"name": OTHER_NAMES.get(code, code), "count": count, "ratio": count / total}
        for key, count in sorted(counts.items())
        if key.startswith("code:") and (code := key.removeprefix("code:"))
    } if enabled else None
    return result
