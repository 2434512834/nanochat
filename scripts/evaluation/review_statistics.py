"""Offline statistics for paired human review."""

from collections import Counter
from itertools import combinations
from math import sqrt
from statistics import mean


def kappa(pairs, *, weighted=False):
    if not pairs:
        return None
    left, right = (Counter(values) for values in zip(*pairs))
    distance = (lambda a, b: (a - b) ** 2) if weighted else (lambda a, b: a != b)
    actual = mean(distance(a, b) for a, b in pairs)
    expected = sum(distance(a, b) * n * m for a, n in left.items() for b, m in right.items()) / len(pairs) ** 2
    return 1 - actual / expected if expected else None


def ordinal_alpha(units):
    units = [values for values in units if len(values) > 1]
    counts = Counter(value for values in units for value in values)
    total = sum(counts.values())
    if total < 2:
        return None

    def distance(left, right):
        if left == right:
            return 0
        low, high = sorted((left, right))
        return (sum(counts[k] for k in range(low, high + 1)) - (counts[low] + counts[high]) / 2) ** 2

    observed = sum(
        2 * sum(distance(a, b) for a, b in combinations(values, 2)) / (len(values) - 1)
        for values in units
    ) / total
    expected = sum(distance(a, b) * n * m for a, n in counts.items() for b, m in counts.items()) / (total * (total - 1))
    return 1 - observed / expected if expected else None


def grouped_interval(groups, rng, draws=1000):
    if len(groups) < 2:
        return None
    conversation_means = [mean(values) for values in groups.values()]
    replicates = sorted(mean(rng.choices(conversation_means, k=len(conversation_means))) for _ in range(draws))
    return [replicates[int((draws - 1) * q)] for q in (0.025, 0.975)]


def _pearson(left, right):
    x_mean, y_mean = mean(left), mean(right)
    a = [x - x_mean for x in left]
    b = [y - y_mean for y in right]
    denominator = sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return sum(x*y for x, y in zip(a, b)) / denominator if denominator else None


def _ranks(values):
    counts = Counter(values)
    positions = {}
    rank = 1
    for value in sorted(counts):
        positions[value] = rank + (counts[value] - 1) / 2
        rank += counts[value]
    return [positions[value] for value in values]


def _kendall(left, right):
    numerator = left_distinct = right_distinct = 0
    for (a, b), (c, d) in combinations(zip(left, right), 2):
        left_distinct += a != c
        right_distinct += b != d
        numerator += ((a > c) - (a < c)) * ((b > d) - (b < d))
    denominator = sqrt(left_distinct * right_distinct)
    return numerator / denominator if denominator else None


def correlations(groups, rng, draws=199):
    """Permute independent conversation averages for a two-sided test."""
    if len(groups) < 3:
        return {"conversations": len(groups), "status": "insufficient_data"}
    left, right = zip(*[(mean(x for x, _ in pairs), mean(y for _, y in pairs)) for pairs in groups.values()])
    report = {"conversations": len(groups), "permutation_draws": draws}
    for name, metric, a, b in (
        ("pearson", _pearson, left, right),
        ("spearman", _pearson, _ranks(left), _ranks(right)),
        ("kendall_tau_b", _kendall, left, right),
    ):
        estimate = metric(a, b)
        p_value = None
        if estimate is not None:
            shuffled = list(b)
            extreme = 0
            for _ in range(draws):
                rng.shuffle(shuffled)
                value = metric(a, shuffled)
                extreme += abs(value) >= abs(estimate) - 1e-12
            p_value = (extreme + 1) / (draws + 1)
        report[name] = {"coefficient": estimate, "p_value": p_value}
    return report
