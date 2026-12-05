import json

import pytest

from nanochat.data_quality.data_catalog import (
    LEXICAL_SHINGLE_JACCARD_ALGORITHM,
    CatalogPolicy,
    CatalogSource,
    build_data_catalog,
    load_verified_data_catalog_snapshot,
)


BOOK_TEXT = "清晨的山谷仍笼罩在薄雾中村民沿着石板小路走向河边远处的渡船正在等待第一批乘客抵达码头"


@pytest.mark.parametrize(
    "left, right, duplicate",
    [
        (BOOK_TEXT, "在" + BOOK_TEXT, True),
        (
            BOOK_TEXT,
            "清晨的山谷仍笼罩在薄雾中研究人员在观测站记录昨夜雷暴造成的降雨和电力中断",
            False,
        ),
        (
            "今天在图书馆归还借阅的历史书籍",
            "今天在实验室调试新的温度传感器",
            False,
        ),
    ],
    ids=["same-passage-with-insertion", "shared-opening-different-content", "unrelated-passages"],
)
def test_chinese_shingles_against_labeled_pairs(tmp_path, left, right, duplicate):
    source = tmp_path / "sample.jsonl"
    rows = [
        {"id": split, "split": split, "text": text, "provenance": "authored-test",
         "license": "CC0-1.0", "language": "zh", "domain": "prose"}
        for split, text in (("train", left), ("val", right))
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    sources = [CatalogSource(source, source.name)]
    legacy = build_data_catalog(sources, policy=CatalogPolicy(
        near_duplicate_confirmation_algorithm=LEXICAL_SHINGLE_JACCARD_ALGORITHM,
        near_duplicate_simhash_hamming=64,  # Isolate word confirmation from candidate misses.
    ))
    updated = build_data_catalog(sources, policy=CatalogPolicy(
        near_duplicate_simhash_hamming=0,  # A nonzero distance must enter via the prefix index.
    ))
    assert legacy["near_duplicates"]["cross_split_confirmed_count"] == 0
    findings = updated["near_duplicates"]["cross_split_confirmed"]
    assert len(findings) == int(duplicate)
    default = build_data_catalog(sources)
    assert default["near_duplicates"]["cross_split_confirmed"] == findings
    if duplicate:
        assert findings[0]["simhash_hamming"] > 0
        assert findings[0]["han_char_shingle_jaccard"] >= 0.8

    for name, catalog in (("legacy", legacy), ("updated", updated)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(catalog), encoding="utf-8")
        rebuilt, _, _ = load_verified_data_catalog_snapshot(
            path, source_root=tmp_path, require_frozen=False, require_training_eligible=False,
        )
        assert rebuilt == catalog
