"""Script classification shared by BASE cleaning and profiling."""

from collections import Counter
from functools import lru_cache

import regex
from opencc import OpenCC

from nanochat.data_quality.text_validation import han_style_evidence, language_prose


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

def character_counts(text):
    counts = Counter()
    for match in CHARACTERS.finditer(text):
        counts[match.lastgroup] += match.end() - match.start()
    return counts



class DialogueScript:
    def __init__(self, simplified=None, traditional=None):
        self.to_simplified = simplified if simplified is not None else OpenCC("t2s.json")
        self.to_traditional = traditional if traditional is not None else OpenCC("s2t.json")
        self.cached_character_counts = lru_cache(maxsize=4096)(character_counts)
        self.cached_script_evidence = lru_cache(maxsize=4096)(self.script_evidence)

    def script_evidence(self, text):
        prose = language_prose(text)
        measure = self.cached_character_counts if len(prose) <= 512 else character_counts
        counts = measure(prose)
        script = han_style_evidence(prose, self.to_simplified, self.to_traditional,
                                    eligible=bool(counts["han"] and not (counts["hiragana"] or counts["katakana"] or counts["hangul"])))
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
