import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import sys

import pyarrow.parquet as pq
import pytest

from data.parquet.quality import sha256_file
from nanochat.corpus.release import release, verify_release
from scripts.blind_compare import challenge, compare


def write(path, *rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )
    return path


def test_provenance_and_mixture(tmp_path):
    a = {"text": "关于星星和月亮的文字介绍", "domain": "science"}
    b = {"text": "利用迭代器依次产生元素", "domain": "code"}
    train = write(
        tmp_path / "t", a, a, b, {"text": "地球上有海洋和陆地", "domain": "science"}
    )
    val = write(tmp_path / "v", {"text": "可以用瓦片来修建屋顶。"})
    out = tmp_path / "out"
    manifest = release([train], [val], out, quotas={"science": 1, "code": 1})
    assert (
        manifest["train_counts"] == {"science": 1, "code": 1}
        and manifest["rejected"] == 2
    )
    digest = sha256_file(out / "release.json")
    assert verify_release(out, digest) == manifest
    rows = pq.read_table(manifest["splits"]["train"]["path"]).to_pylist()
    for row in rows:
        assert row["source_sha256"] == sha256_file(train)
        assert (
            json.loads(train.read_text().splitlines()[row["line"] - 1])["text"]
            == row["text"]
        )
    with pytest.raises(FileExistsError):
        release([train], [val], out)
    with pytest.raises(ValueError, match="manifest"):
        verify_release(out, "0" * 64)
    extra = out / "train" / "unlisted.parquet"
    extra.touch()
    with pytest.raises(ValueError, match="loader"):
        verify_release(out, digest)
    train.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="bytes changed"):
        verify_release(out, digest)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "{}",
        "null",
        '{"text":"a","text":"b"}',
        '{"text":"a","n":1e500}',
        '{"text":"\ufffd"}',
        '{"text":"\\ud800"}',
        '{"text":"<|bos|>"}',
    ],
)
def test_invalid_release(tmp_path, raw):
    path = tmp_path / "t"
    path.write_text(raw, encoding="utf8")
    val = write(tmp_path / "v", {"text": "海边山林的风景优美"})
    with pytest.raises(ValueError):
        release([path], [val], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_near_split_and_concurrent_publication(tmp_path):
    doc = "万物生长需要足够水分和阳光并保持土壤适宜的温度和湿度"
    t = write(tmp_path / "t", {"text": doc})
    v = write(tmp_path / "v", {"text": doc + "呀"})
    with pytest.raises(ValueError, match="Cross-split"):
        release([t], [v], tmp_path / "out")
    write(v, {"text": "秋天湖水非常清澈。"})

    def compete(_):
        try:
            return release([t], [v], tmp_path / "out")
        except FileExistsError:
            return None

    with ThreadPoolExecutor(2) as pool:
        assert sum(bool(x) for x in pool.map(compete, range(2))) == 1


def test_release_cli_accepts_external_relative_sources_and_output(tmp_path, monkeypatch, capsys):
    from scripts import corpus_release

    repo = tmp_path / "checkout"
    repo.mkdir()
    train = write(tmp_path / "train.jsonl", {"text": "山间春雨过后，石阶旁长起新绿。"})
    val = write(tmp_path / "val.jsonl", {"text": "历史课上学习了海上贸易的发展。"})
    output = tmp_path / "release"
    monkeypatch.chdir(repo)
    monkeypatch.setattr(sys, "argv", ["corpus_release", "--train", "../train.jsonl",
                                     "--val", "../val.jsonl", "--out", "../release"])

    corpus_release.main()

    report = json.loads(capsys.readouterr().out)
    manifest = verify_release(output, report["sha256"])
    assert {pq.read_table(manifest["splits"][split]["path"])["source_sha256"][0].as_py()
            for split in ("train", "val")} == {sha256_file(train), sha256_file(val)}
    assert not list(repo.iterdir())


def test_blind_protocol(tmp_path):
    row = {
        "id": "private-key",
        "domain": "<site>",
        "slice": "fixed",
        "metric": "exact",
        "messages": [{"role": "user", "content": "首都是哪里"}],
        "answer": "藏宝岛",
    }
    suite = write(tmp_path / "s", row)
    train = write(tmp_path / "train", {"text": "户外运动和天气预报。"})
    digest = sha256_file(suite)
    args = (suite, digest, [train])
    _, ids, public, _ = challenge(*args)
    assert b"private-key" not in public and "藏宝岛".encode() not in public
    run = {
        "model": "<script>",
        "budget": 8,
        "public_sha256": sha256(public).hexdigest(),
        "predictions": {next(iter(ids)): "藏宝岛"},
    }
    path = write(tmp_path / "run", run)
    report = compare(*args, [path], tmp_path / "report")
    assert report["models"]["<script>"]["overall"]["correct"] == 1
    html = (tmp_path / "report" / "index.html").read_text()
    assert "<script>" not in html and "&lt;site&gt;" in html
    assert "<details>" in html and "藏宝岛" in html and "8 个生成 token" in html
    hostile = write(
        tmp_path / "hostile",
        {**run, "predictions": {next(iter(ids)): "</td><script>alert(1)</script>"}},
    )
    compare(*args, [hostile], tmp_path / "escaped")
    page = (tmp_path / "escaped" / "index.html").read_text()
    assert "<script>" not in page and "&lt;script&gt;" in page
    mismatch = write(tmp_path / "run2", {**run, "model": "second", "budget": 9})
    with pytest.raises(ValueError, match="budgets"):
        compare(*args, [path, mismatch], tmp_path / "bad")
    for patch in [{"predictions": {}}, {"public_sha256": "other"}]:
        with pytest.raises(ValueError):
            compare(*args, [write(path, {**run, **patch})], tmp_path / "bad")
    write(train, {"text": "练习题：首都是哪里？请作答。"})
    with pytest.raises(ValueError, match="leaked"):
        challenge(*args)
