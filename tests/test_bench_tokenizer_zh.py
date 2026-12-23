"""Small, offline checks for the paired Chinese tokenizer benchmark."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.bench_tokenizer_zh import PROBES, benchmark, main, sample


def write_parquet(path, rows):
    pq.write_table(pa.Table.from_pylist([
        {"text": "\n".join(turns), "turns": turns} for turns in rows
    ]), path)


def test_source_and_completed_dialogue_overlap_excluded(tmp_path):
    train, val = tmp_path / "a.parquet", tmp_path / "b.parquet"
    write_parquet(train, [["请看Ａ", "确认", "还有问题"]])
    write_parquet(val, [["请看A", "确认"], ["请看A", "确认", "不同尾句"],
                        ["保留", " 原文 "], ["保留", "原文"], ["另一个", "答复"]])
    original, _, keys, _ = sample(train, 1)
    docs, _, _, info = sample(val, 2, keys)
    assert original == ["请看Ａ\n确认\n还有问题"]
    assert docs == ["保留\n 原文 ", "另一个\n答复"]
    assert info["skips"] == {"train_overlap": 2, "duplicate": 1}
    with pytest.raises(ValueError, match="Insufficient independent"):
        sample(val, 3, keys)


def test_bad_row_is_explicitly_rejected(tmp_path):
    source = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist([{"text": "污染", "turns": ["问", "答"]}]), source)
    with pytest.raises(ValueError, match="inconsistent"):
        sample(source, 1)


def test_small_corpus_cannot_claim_target_vocabulary():
    with pytest.raises(ValueError, match="Expected 13000 entries"):
        benchmark(["aaaa", "bbbb"], [], [], (13000, 32768), 2, 1)


def test_two_vocabularies_roundtrip_and_cli_safeguards(tmp_path):
    train, val, out = (tmp_path / name for name in ("train.parquet", "val.parquet", "result.json"))
    write_parquet(train, [["训练文本测试", "这是很长的回复内容"], ["杭州", "还有南京和苏州"]])
    write_parquet(val, [["中英 API", "答复", "用户<|bos|>你好吗？", "挺好🙂"], ["１２", "two"]])
    args = ["--train", str(train), "--val", str(val), "--train-count", "2", "--val-count", "2",
            "--sizes", "267", "274", "--runs", "2", "--warmup", "1", "--output", str(out)]
    with pytest.raises(SystemExit):
        main([*args, "--val", str(train)])
    with pytest.raises(SystemExit):
        main([*args, "--runs", "1"])
    assert not out.exists()
    main(args)
    payload = out.read_bytes()
    result = json.loads(payload)
    assert result["order"] == [267, 274]
    assert result["train"]["sampled_text_stream_sha256"] != result["validation"]["sampled_text_stream_sha256"]
    for row in result["results"].values():
        checks = row["checks"]
        assert checks["multi_turn"]["dialogues"] == 1
        assert checks["chat"]["messages"] == 6
        assert 0 < checks["chat"]["supervised"] < checks["chat"]["tokens"]
        assert checks["validation"]["round_trips"] == 2
        assert {k: v["round_trips"] for k, v in checks["probes"].items()} == {
            k: len(examples) for k, examples in PROBES.items()
        }
        assert checks["probes"]["empty"]["bytes_per_token"] is None
        assert len(row["runs"]) == 2
        for mode in ("encode", "decode"):
            assert row["summary"][f"{mode}_tokens_s"]["mean"] > 0
            assert row["summary"][f"{mode}_mib_s"]["cv"] >= 0
    with pytest.raises(SystemExit):
        main(args)
    assert out.read_bytes() == payload
