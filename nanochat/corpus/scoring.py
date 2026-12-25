"""Explainable per-record scores on top of training_ops' structural checks."""

from collections import Counter
from itertools import groupby
import math
import re
import unicodedata

from nanochat.training_ops.quality_rules import STRUCTURAL, configuration, content, signals


UNKNOWN = "UNKNOWN"
SEMANTIC = {"qa_relevance", "reply_completeness", "context_continuity", "factual_consistency"}
POSITIVE = {"text_integrity", "han_ratio", "content_ratio", "information_density",
            "role_consistency"} | SEMANTIC
NEGATIVE = {"repeat_chars", "repeat_sentences", "repeat_ngrams", "abnormal_symbols",
            "punctuation_anomaly", "garbled_ratio", "short_filler", "advertising",
            "template_markers", "answer_missing", "possible_truncation", "repeat_answers"}
DEFAULT_WEIGHTS = {
    "text_integrity": 2, "content_ratio": 1, "repeat_chars": 1, "repeat_sentences": 1,
    "repeat_ngrams": 1, "garbled_ratio": 2, "advertising": 2, "repeat_answers": 1,
    "punctuation_anomaly": 1, "short_filler": 1,
}
DEFAULT_BUCKETS = {"A": .9, "B": .75, "C": .55, "D": .35, "E": 0}


def _ratio(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _repeat(items):
    counts = Counter(items)
    count = sum(counts.values())
    return (count - len(counts)) / count if count else 0.


def _features(text, pairs, issues, stats, dialogue, n):
    answers = [answer.strip() for _, answer in pairs if answer.strip()]
    length = max(1, len(text))
    chars = [c for c in text if not c.isspace()]
    valid = sum(c.isalnum() for c in chars)
    repeated = sum(max(0, sum(1 for _ in run) - 2) for _, run in groupby(chars))
    fragments = (v.strip() for v in re.split(r"[。？！!?\r\n]+", text))
    sentences = [v for v in fragments if v]
    garbage = len(re.findall(r"\ufffd|锟斤拷|烫烫烫|Ã.|â€", text))
    truncation = bool(re.search(r"(?:[，、（【“《]|<truncated>|\[截断\])\s*$", text))
    bad_role = bool(issues & {"invalid_messages", "invalid_role", "invalid_order"})
    return {
        "text_integrity": int(not (issues & STRUCTURAL) and not truncation),
        "han_ratio": stats.get("han", 0) / length,
        "content_ratio": valid / max(1, len(chars)),
        "repeat_chars": repeated / max(1, len(chars)),
        "repeat_sentences": _repeat(sentences),
        "repeat_ngrams": _repeat(text[i:i+n] for i in range(len(text) - n + 1)),
        "abnormal_symbols": sum(unicodedata.category(c)[0] in "CS" for c in chars) / max(1, len(chars)),
        "punctuation_anomaly": int("punctuation_ratio" in issues or bool(re.search(r"[!！?？。,.，]{5}", text))),
        "garbled_ratio": garbage / length,
        "short_filler": int(bool(re.fullmatch(r"[嗯哦呃啊哈呵哼…!！。?？\s]{1,8}", answers[-1] if answers else text))),
        "advertising": int("advertising" in issues),
        "template_markers": int(bool(re.search(r"\{\{[^{}]+\}\}|\$\{\w+\}|<占位符>|\[填入.+?\]", text))),
        "information_density": stats.get("distinct_char_ratio_sum", 0.),
        "role_consistency": int(not bad_role) if dialogue else UNKNOWN,
        "answer_missing": int("empty_answer" in issues or not answers) if dialogue else UNKNOWN,
        "possible_truncation": int(truncation),
        "repeat_answers": _repeat(answers) if answers else UNKNOWN,
        **dict.fromkeys(SEMANTIC, UNKNOWN),
    }


class Scorer:
    def __init__(self, *, weights=None, buckets=None, ngram=5, rules=None,
                 local_scorer=None, local_model=None):
        self.rules = configuration(rules)
        self.weights = DEFAULT_WEIGHTS if weights is None else weights
        self.buckets = DEFAULT_BUCKETS if buckets is None else buckets
        if (not isinstance(self.weights, dict) or set(self.weights) - POSITIVE - NEGATIVE
                or not all(type(w) in (int, float) and math.isfinite(w) and w > 0
                           for w in self.weights.values()) or not self.weights):
            raise ValueError("Expected positive finite quality weights")
        if (set(self.buckets) != set("ABCDE") or self.buckets["E"] != 0
                or not all(_ratio(v) for v in self.buckets.values())
                or not all(self.buckets[a] > self.buckets[b] for a, b in zip("ABCD", "BCDE"))):
            raise ValueError("Quality floors must satisfy 1 >= A > B > C > D > E = 0")
        if type(ngram) is not int or not 1 <= ngram <= 64:
            raise ValueError("Expected ngram in [1,64]")
        self.ngram = ngram
        if (local_scorer is None) != (local_model is None) or (
                local_scorer is not None and (not callable(local_scorer) or not isinstance(local_model, str)
                                              or not local_model.strip())):
            raise ValueError("Local scoring requires a callback and model version")
        self.local_scorer, self.local_model = local_scorer, local_model

    def inspect(self, row, text=None, *, error=None):
        issues = set()
        dialogue = bool({"turns", "messages", "question", "prompt"} & row.keys())
        if error and not (error == "Missing text field: text" and dialogue):
            issues.add("invalid_format")
        text, pairs = content(row, text, issues)
        if not text.strip():
            issues.add("empty_text")
        paragraphs, stats = signals(text, self.rules, issues) if text else ([], {})
        metrics = _features(text, pairs, issues, stats, dialogue, self.ngram)
        if self.local_scorer is not None and not issues & STRUCTURAL:
            scores = self.local_scorer(text, pairs)
            if (not isinstance(scores, dict) or set(scores) - SEMANTIC
                    or any(not _ratio(v) for v in scores.values())):
                raise ValueError("Invalid local semantic scores")
            metrics.update(scores)
        active = {k: w for k, w in self.weights.items() if metrics[k] != UNKNOWN}
        if not active:
            raise ValueError("All selected quality metrics are UNKNOWN")
        largest = max(active.values())
        total = math.fsum(w / largest for w in active.values())
        penalties = {k: ((1. - metrics[k]) if k in POSITIVE else metrics[k]) * (w / largest) / total
                     for k, w in active.items()}
        score = max(0., 1. - math.fsum(penalties.values()))
        bucket = next(k for k in "ABCDE" if score >= self.buckets[k])
        if issues & STRUCTURAL:
            score, bucket = 0., "E"
        reasons = sorted(issues | {k for k in NEGATIVE if metrics[k] != UNKNOWN and metrics[k] > 0})
        result = dict(quality_score=score, quality_bucket=bucket, quality_reasons=reasons,
                      dimensions=metrics, penalties=penalties, local_model=self.local_model)
        return result, text, pairs, paragraphs
