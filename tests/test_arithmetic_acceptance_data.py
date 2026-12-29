from itertools import combinations_with_replacement

from data.arithmetic_acceptance import Case, SEED, TEST, carry_signature, make_splits, render


def test_multicolumn_reference_can_carry_more_than_one():
    row = render(Case((97, 98, 99, 99), "four_term"), "C", "test")
    assert row["expected"] == 393
    assert row["columns"] == ((33, 3, 3), (39, 9, 3))
    assert row["verification"] == 294
    assert row["reference"] == "计划：从个位向高位逐位相加\n逐位：33,3,3;39,9,3\n校验：294\n答案：393"
    assert "393" not in row["prompt"]


def test_frozen_math_cohorts_preserve_test_counts_when_base_covers_most_single_digits():
    remaining = {(0, value) for value in range(10)} | {(4, 7), (6, 9), (9, 9)}
    base = set(combinations_with_replacement(range(10), 2)) - remaining
    base.add((19, 65))
    splits, small, signatures = make_splits(base, SEED)
    groups = {split: {row.key for row in rows} for split, rows in splits.items()}
    assert sum(count for count, _ in TEST.values()) == len(splits["test"]) == 1800
    assert len({row.key for row in splits["test"] if row.kind == "one_digit"}) == 9
    assert not groups["test"] & (groups["train"] | groups["dev"] | base)
    assert carry_signature((19, 65)) not in signatures
    assert all(len(fold["train"]) == n for n, fold in small.items())
    assert all(len(fold["test"]) == 100 for fold in small.values())
    assert all(max(row.operands) < 100 and len(row.operands) in (2, 4) for row in splits["train"])
    assert all(len(row.operands) == 16 for row in splits["test"] if row.kind == "sixteen_term")
