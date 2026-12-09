"""Message coverage for the BASE audit, independent of its script classification."""

from collections import Counter
from functools import lru_cache
from itertools import groupby
import json
import re
from unicodedata import normalize

import regex
from opencc import OpenCC

from data.base.dialogue_language_lexicon import lexical_language, script_supports, technical_word
from nanochat.data_quality.text_validation import HANGUL, KANA, language_prose


ALGORITHM_VERSION = "nanochat.base_language_composition.v2"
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
QUOTED = r"""(?:"(?:[^"\\\n]|\\[^\n])*"|'[^'\n]*')"""
SHELL_PRINT = rf"(?:echo|printf)[ \t]+(?:-[A-Za-z]+[ \t]+)*{QUOTED}"
SHELL_LINE = re.compile(
    rf"(?m)^[ \t]*(?:\$[ \t]+)?(?:{SHELL_PRINT}"
    rf"(?:[ \t]+(?:{QUOTED}|[A-Za-z_./][\w./-]*))*"
    r"|echo[ \t]+(?:-[A-Za-z]+[ \t]+)*\$?[\w./-]+)[ \t]*;?[ \t]*$"
)
INLINE_PRINT = re.compile(
    rf"(?<![A-Za-z0-9_])(?:{SHELL_PRINT}|(?:print|console\.log)\([^()\n]*\))"
)
HTML_TAG = re.compile(r"</?[A-Za-z][\w:-]*(?:[ \t]+[^<>\n]*)?/?>")
LATEX = re.compile(
    r"\\(?:[dt]?frac|sqrt|sum|int|alpha|beta|gamma|delta|theta|lambda|pi|cdot|times)(?![A-Za-z])"
    r"(?:[ \t]*(?:\{[^{}\n]*\}|\[[^\]\n]*\])){0,3}"
)
PREFIX_MATH = regex.compile(
    r"[√∛∜∑∏∫][ \t]*(?:\([\p{Latin}\p{Greek}\p{N} \t.+*/^×÷−=-]+\)|[\p{L}\p{N}])"
)
VARIABLE = r"(?:\p{Nd}+(?:\.\p{Nd}+)?|[\p{Latin}\p{Greek}]{1,2}\p{Nd}*)"
EQUATION = regex.compile(
    rf"(?<![\p{{Latin}}\p{{Greek}}\p{{Nd}}_]){VARIABLE}[ \t]*[=≈≤≥≠][ \t]*{VARIABLE}"
    r"(?![\p{Latin}\p{Greek}\p{Nd}_])"
)
# Require recognizable syntax before excluding an entire unfenced line.
NON_PROSE_LINE = re.compile(
    r"(?m)^[^\S\n]*(?:"
    r"(?:def|class|function|fn)\s+\w+\s*(?:\([^\n]*\)\s*(?:->[^\n:{]+)?\s*[:{][^\n]*|:\s*)"
    r"|(?:from[ \t]+[\w.]+[ \t]+)?import[ \t]+[\w.*]+"
    r"(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*[\w.]+(?:[ \t]+as[ \t]+\w+)?)*"
    r"|(?:const|let|var)[ \t]+[A-Za-z_]\w*[ \t]*[=:][^\n]+"
    rf"|[A-Za-z_]\w*[ \t]*(?:=|:=)[ \t]*(?:{QUOTED}|[-+]?\d+(?:\.\d+)?|None|True|False"
    r"|[A-Za-z_]\w*(?:\.\w+)*\([^()\n]*\)|\[[^\]\n]*\]|\{[^}\n]*\})[ \t]*;?"
    r"|[A-Za-z_]\w*(?:\.\w+)*\([^\n]*\)[ \t]*;?"
    r"|(?i:SELECT[ \t]+[^\n]+?[ \t]+FROM\b|SELECT[ \t]+\d+[ \t]*(?=;|$)|INSERT[ \t]+INTO\b"
    r"|CREATE[ \t]+TABLE\b|UPDATE[ \t]+\S+[ \t]+SET\b|DELETE[ \t]+FROM\b)[^;\n]*;?"
    r")[ \t]*$"
)
CODE_BLOCK = re.compile(
    r"(?m)^[ \t]*(?:(?:async[ \t]+)?def[ \t]+\w+\([^\n]*\)[^\n]*:|"
    r"class[ \t]+\w+[^\n]*:|for[ \t]+\w+[ \t]+in[ \t]+[^\n]+:)[ \t]*\n"
    r"(?:[ \t]+[^\n]*\n?|[ \t]*\n)+"
)
SQL_SELECT = (
    r"SELECT\s+[^;]+?\s+FROM\s+[\w.]+"
    r"(?:\s+(?:WHERE|(?:LEFT\s+|INNER\s+)?JOIN|GROUP\s+BY|ORDER\s+BY|LIMIT|HAVING|UNION)\s+[^;]+)?"
)
SQL_QUERY = re.compile(rf"\s*{SQL_SELECT}\s*;?\s*", re.I)
INLINE_SQL = re.compile(r"(?<![A-Za-z0-9_])SELECT[ \t]+[^;\n]+?[ \t]+FROM[ \t]+[^;\n]+;")
FORMULA_ATOM = r"\(?(?:\p{Nd}+(?:\.\p{Nd}+)?|[\p{Latin}\p{Greek}]\p{Nd}*)\)?"
BARE_FORMULA = regex.compile(
    rf"(?m)^[ \t]*{FORMULA_ATOM}(?:[ \t]*[-+*/^=×÷−≤≥≠±][ \t]*{FORMULA_ATOM})+[ \t]*$"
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
# OpenCC identifies orthography. These cues identify Chinese wording before consulting OpenCC.
CHINESE_WORDING = re.compile(
    r"[请請这這们們吗嗎么麼]|[我你](?:的|很|想|要|会|會|是|有|在|不|就|都)|"
    r"今天|昨天|明天|你好|您好|很好|很快|正在|因为|因為|所以|但是|可以|是否|就是|"
    r"没[有法]|沒[有法]|代码|代碼|讀取|结果|結果|乱码|亂碼|測試|简体|簡體|繁体|繁體|"
    r"训练模型|訓練模型|欢迎|歡迎|谢谢|謝謝|文件[夹夾]|多少|知道|美国|美國"
)


def short_cache(function):
    cached = lru_cache(maxsize=4096)(function)

    def measure(text):
        return (cached if len(text) <= 512 else function)(text)

    return measure


def composition_prose(content):
    prose = normalize("NFKC", content).replace("\r\n", "\n").replace("\r", "\n")
    prose = NON_LEXICAL.sub("", language_prose(prose))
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
    prose = CODE_BLOCK.sub(" ", URL.sub(" ", HTML_TAG.sub(" ", prose)))
    prose = NON_PROSE_LINE.sub(" ", SHELL_LINE.sub(" ", prose))
    prose = INLINE_PRINT.sub(" ", INLINE_SQL.sub(" ", prose))
    prose = PREFIX_MATH.sub(" ", LATEX.sub(" ", prose))
    return EQUATION.sub(" ", BARE_FORMULA.sub(" ", prose))


class LanguageComposition:
    def __init__(self, script, detect, minimum_share, *, minimum_letters=8):
        self.script = script
        self.detect = detect
        self.minimum_share = minimum_share
        self.minimum_letters = minimum_letters
        self.to_japanese = OpenCC("t2jp.json")
        self.simplified_glyph = lru_cache(maxsize=4096)(self.simplified_glyph)
        self.message = short_cache(self.message)

    def simplified_glyph(self, char):
        """Find simplified forms with a different modern Japanese glyph."""
        traditional = self.script.to_traditional.convert(char)
        return traditional != char and self.to_japanese.convert(traditional) != char

    def fragment_language(self, script, piece, words, size):
        if not self.detect or size < self.minimum_letters:
            return "unknown"
        if len(words) < 2 and script in ("latin", "cyrillic"):
            return "unknown"
        lexical = lexical_language(script, words)
        if lexical:
            return lexical
        if script in ("latin", "cyrillic"):
            if len({word.casefold() for word in words}) < 2:
                return "unknown"
            if len(words) <= 4 and all(word.istitle() for word in words):
                return "unknown"
        code, _ = self.detect(piece)
        return code if script_supports(script, code) else "unknown"

    def message(self, content):
        prose = composition_prose(content)
        letters = Counter()
        has_han = False
        han_styles = set()
        for clause in CLAUSE.split(prose):
            for script, run in groupby(WORDS.finditer(clause), key=lambda word: word.lastgroup):
                spans = list(run)
                piece = clause[spans[0].start():spans[-1].end()]
                words = [match[0] for match in spans]
                size = sum(char.isalpha() for word in words for char in word)
                if script == "cjk":
                    if KANA.search(piece):
                        code = "ja"
                    elif HANGUL.search(piece):
                        code = "ko"
                    else:
                        has_han = True
                        code = "unknown"
                        if CHINESE_WORDING.search(piece) or any(map(self.simplified_glyph, piece)):
                            code = "zh"
                            evidence = (self.script.cached_script_evidence if len(piece) <= 512
                                        else self.script.script_evidence)
                            han_styles.update(evidence(piece)[1])
                else:
                    if script == "latin":
                        prose_words = [word for word in words if not technical_word(word)]
                        if len(prose_words) < len(words):
                            prose_letters = sum(char.isalpha() for word in prose_words for char in word)
                            letters["unknown"] += size - prose_letters
                            words, piece, size = prose_words, " ".join(prose_words), prose_letters
                    code = self.fragment_language(script, piece, words, size)
                if size:
                    letters[code] += size
        if not letters:
            return frozenset(("no_natural_language",)), frozenset()

        codes = letters.keys() - {"unknown", "zh"}
        other = codes - CODE_KEYS.keys()
        labels = {CODE_KEYS[code] for code in codes & CODE_KEYS.keys()}
        if other:
            labels.add("other_language")
        if has_han:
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
