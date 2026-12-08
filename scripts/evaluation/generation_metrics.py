"""Response-level measurements aggregated over a collection of planned turns."""

from collections import Counter
from unicodedata import normalize


class GenerationMetrics:
    def __init__(self):
        self.planned = 0
        self.generated = 0
        self.normal_stops = 0
        self.empty = 0
        self.truncated = 0
        self.tokens = 0
        self.characters = 0
        self.repeat_chars = 0
        self.repeat_bigrams = 0
        self.lengths = Counter()
        self.checked = Counter()
        self.passed = Counter()
        self.ngrams = (Counter(), Counter())
        self.distinct_ratio_sums = [0.0, 0.0]
        self.distinct_eligible = [0, 0]

    def add(self, row):
        self.planned += 1
        if row.get("status") != "generated":
            return
        self.generated += 1
        self.normal_stops += row.get("finish_reason") in {"eos", "stop_token"}
        self.truncated += row.get("finish_reason") in {"context_truncated", "max_new_tokens"}
        text = normalize("NFC", row.get("generation", "")).strip()
        self.empty += not text
        self.tokens += row.get("generated_tokens", 0)
        for name, correct in row.get("verifiable_checks", {}).items():
            self.checked[name] += 1
            self.passed[name] += correct
        self.characters += len(text)
        self.lengths[len(text)] += 1
        symbols = [char for char in text if not char.isspace()]
        for index, corpus_counts in enumerate(self.ngrams):
            n = index + 1
            response_counts = Counter(tuple(symbols[i:i + n]) for i in range(len(symbols) - n + 1))
            corpus_counts.update(response_counts)
            total = sum(response_counts.values())
            repetitions = total - len(response_counts)
            if total:
                self.distinct_ratio_sums[index] += len(response_counts) / total
                self.distinct_eligible[index] += 1
            if n == 1:
                self.repeat_chars += repetitions
            else:
                self.repeat_bigrams += repetitions

    def report(self):
        def ratio(numerator, denominator):
            return numerator / denominator if denominator else None

        unigrams, bigrams = self.ngrams
        unigram_count, bigram_count = sum(unigrams.values()), sum(bigrams.values())
        return {
            "planned_responses": self.planned,
            "generated_responses": self.generated,
            "normal_stop_rate": ratio(self.normal_stops, self.generated),
            "empty_response_rate": ratio(self.empty, self.generated),
            "length_truncation_rate": ratio(self.truncated, self.generated),
            "average_response_tokens": ratio(self.tokens, self.generated),
            "average_response_chars": ratio(self.characters, self.generated),
            "char_repetition_rate": ratio(self.repeat_chars, unigram_count),
            "ngram_repetition_rate": ratio(self.repeat_bigrams, bigram_count),
            "repetition_ngram_size": 2,
            "distinct_1": ratio(len(unigrams), unigram_count),
            "distinct_2": ratio(len(bigrams), bigram_count),
            "distinct_1_macro": ratio(self.distinct_ratio_sums[0], self.distinct_eligible[0]),
            "distinct_2_macro": ratio(self.distinct_ratio_sums[1], self.distinct_eligible[1]),
            "response_length_distribution": dict(sorted(self.lengths.items())),
            "verifiable_checks": {
                name: {"scored": total, "accuracy": ratio(self.passed[name], total)}
                for name, total in sorted(self.checked.items())
            },
            "instruction_violation_rate": ratio(
                self.checked["verifiable_instruction"] - self.passed["verifiable_instruction"],
                self.checked["verifiable_instruction"],
            ),
        }
