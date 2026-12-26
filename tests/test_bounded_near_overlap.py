"""Differential coverage for exact threshold pruning and release-side shingle reuse."""
from collections import defaultdict
import hashlib
import json
import math

import pytest

from eval import near_overlap


def _case(name, text):
    return dict(id=name, messages=[dict(role="user", content=text)])


def _dense(text, prompts, width, minimum):
    def grams(value):
        return {value[i:i + width] for i in range(len(value) - width + 1)}

    document = grams(text)
    result = {}
    for prompt in prompts:
        query = grams(prompt)
        if text == prompt or (minimum is not None and len(prompt) >= minimum and prompt in text):
            result[prompt] = 1.
        elif query & document:
            result[prompt] = len(query & document) / len(query | document)
    return result


@pytest.mark.parametrize("width", [2, 4, 12])
@pytest.mark.parametrize("containment", [False, True])
def test_block_scores_match_exhaustive_distinct_sets(monkeypatch, width, containment):
    monkeypatch.setattr(near_overlap, "_SHINGLE_BLOCK", 7)
    minimum = width if containment else None
    prompts = ["短", "abcdefgh", "aaaaaaaaaaaaaa", "中文跨边界题目保留连续匹配", "后缀保留到最后一个字母"]
    sizes, index = {}, defaultdict(list)
    for prompt in prompts:
        grams = near_overlap._shingles(prompt, width)
        sizes[prompt] = len(grams)
        for gram in grams:
            index[gram].append(prompt)
    unique = "".join(chr(0x4E00 + i) for i in range(80))
    scattered = "x".join(sorted(near_overlap._shingles(prompts[3], width), reverse=True))
    for text in (*prompts, "abc", "a" * 300, unique + scattered, unique + prompts[4],
                 unique[:41] + prompts[3] + unique, prompts[3] + unique + prompts[3]):
        expected = _dense(text, prompts, width, minimum)
        assert dict(near_overlap._scores(text, index, sizes, width, minimum)) == expected
        for threshold in (math.nextafter(0., 1.), .2, .8, 1.):
            actual = near_overlap._scores(text, index, sizes, width, minimum, threshold=threshold)
            assert dict(actual) == {p: v for p, v in expected.items() if v >= threshold}


def test_distinct_count_tie_and_one_ulp_above(tmp_path, monkeypatch):
    monkeypatch.setattr(near_overlap, "_SHINGLE_BLOCK", 4)
    source = tmp_path / "train.jsonl"
    # Five prompt bigrams out of eleven distinct document bigrams, despite many windows.
    source.write_text(json.dumps(dict(text="abcdefghijk" + "k" * 120)), encoding="utf8")
    cases = [_case("test", "abcdef")]
    threshold = 5 / 11
    report = near_overlap.scan_near_overlap(cases, [source], width=2, threshold=threshold)
    assert report["matches"]["test"]["score"] == threshold
    above = math.nextafter(threshold, 1.)
    assert not near_overlap.scan_near_overlap(cases, [source], width=2, threshold=above)["matches"]


def test_long_tail_and_first_witness_survive_pruning(tmp_path, monkeypatch):
    block = 16
    monkeypatch.setattr(near_overlap, "_SHINGLE_BLOCK", block)
    original = near_overlap._shingles
    calls = []

    def record(text, width):
        calls.append(len(text))
        return original(text, width)

    monkeypatch.setattr(near_overlap, "_shingles", record)
    prompt = "abcdefgh"
    prefix = "".join(chr(0x4E00 + i) for i in range(127))
    # All five query shingles occur in the first row, but never contiguously.
    rows = [prefix + "efghxdefgxcdexbcdeixabcdxcdef", prefix + prompt, prompt]
    raw = ("\n" + "\n".join(json.dumps(dict(text=t), ensure_ascii=False) for t in rows)).encode()
    path = tmp_path / "data.jsonl"
    path.write_bytes(raw)
    cases = [_case("a", prompt), _case("b", "ＡＢＣＤｅｆｇｈ")]
    report = near_overlap.scan_near_overlap(cases, [path], threshold=1., min_contained_chars=8)
    assert report["matches"] == {key: dict(source=str(path), line=3, score=1.) for key in ("a", "b")}
    assert report["sources"] == [dict(path=str(path), rows=3, sha256=hashlib.sha256(raw).hexdigest())]
    assert max(calls) <= block + 3
    calls.clear()
    path.write_bytes(raw + b'\n{"text":null}\n')
    with pytest.raises(ValueError, match="data.jsonl:5:"):
        near_overlap.scan_near_overlap(cases, [path], threshold=1.)
    # One prompt, one block per long row and one complete short row.
    assert calls == [len(prompt), block + 3, block + 3, len(prompt)]


def test_release_reuses_complete_sets_and_indexes_excluded_rows(monkeypatch):
    import nanochat.corpus.release as release

    calls = []
    original = near_overlap._shingles

    def record(text, width):
        calls.append(text)
        return original(text, width)

    monkeypatch.setattr(near_overlap, "_shingles", record)
    monkeypatch.setattr(release, "_shingles", record)
    records = [dict(text=text, split=split, quality=1 - i / 10, record_sha256=str(i),
                    source="input", line=i)
               for i, (text, split) in enumerate([("abcdefgh", "train"), ("abcdefghi", "train"),
                                                  ("bcdefghi", "val")], 1)]
    dropped = []
    rows = release._deduplicate(records, dropped, 5 / 6)
    assert next(rows) == records[0]
    with pytest.raises(ValueError, match="Cross-split overlap at input:3"):
        next(rows)
    assert dropped == [dict(records[1], reason="near_duplicate")]
    assert calls == [r["text"] for r in records]
