"""Future offline WSL coverage. No network, generation, model, or accelerator needed."""

import json
from pathlib import Path
import struct

import pytest

from nanochat.corpus import Registry
from nanochat.corpus.documents import token_windows
from nanochat.corpus.scoring import Scorer
from scripts.corpus_assets import publish


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _source(root, name, rows, *, stage="sft", split="train", **options):
    path = root / f"{name}.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return dict(dataset_id=name, source_path=str(path), training_stage=stage, split=split, **options)


def _read(root, name):
    return [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines()]


def test_registry_deferred_inventory_views_and_parent_boundaries(tmp_path):
    csv = tmp_path / "inventory.csv"
    csv.write_text("类别,用途,集合,记录数,相对路径\n中文单轮对话,LCCC,train,12,dialogues/accepted/train/zh_single_turn/\n",
                   encoding="utf-8-sig")
    cfg = dict(inventory=dict(path=str(csv)))
    registry = Registry.from_config(cfg)
    row, = registry.datasets.values()
    assert row["record_count"] == 12 and row["sha256"] is None
    with pytest.raises(ValueError, match="root"):
        list(registry.training_sources("sft"))
    parent = _source(tmp_path, "parent", [{"text": "正文"}], stage="base")
    derived = _source(tmp_path, "derived", [{"text": "另一个版本"}], split="test", parent_dataset="parent")
    with pytest.raises(ValueError, match="Parent"):
        Registry.from_config(dict(sources=[parent, derived]))
    view = dict(parent_dataset="parent", dataset_id="cpt1", training_stage="cpt")
    registry = Registry.from_config(dict(sources=[parent], views=[view]))
    source, = registry.training_sources("cpt")
    assert source["sha256"] == registry.datasets["parent"]["sha256"]
    assert source["path"] == Path(parent["source_path"]).resolve().as_posix()


def test_typed_token_blocks_and_corrupt_shard(tmp_path):
    path = tmp_path / "tokens.bin"
    path.write_bytes(struct.pack(">3H", 3, 2, 1))
    source = dict(dataset_id="tokens", source_path=str(path), training_stage="base", split="train",
                  reader=dict(dtype="uint16", byteorder="big", vocab_size=4))
    registry = Registry.from_config(dict(sources=[source]))
    assert registry.datasets["tokens"]["token_count"] == 3
    assert [list(block) for _, block in registry.token_blocks("tokens", block_tokens=2)] == [[3, 2], [1]]
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="aligned"):
        Registry.from_config(dict(sources=[source]))


def test_document_full_text_and_context_only_overlap(tmp_path):
    row = dict(article="第一段\n\n第二段。", heading="标题", document_id="doc")
    source = _source(tmp_path, "paper", [row], stage="base", domain="technical",
                     reader=dict(text_field="article"))
    cfg = _json(tmp_path / "register.json", dict(sources=[source]))
    options = _json(tmp_path / "docs.json", dict(fields=dict(title="heading")))
    publish("documents", cfg, tmp_path / "docs", options=options, dataset_id="paper")
    doc, = _read(tmp_path / "docs", "documents.jsonl")
    assert doc["body"] == row["article"]
    assert doc["paragraphs"] == ["第一段", "第二段。"]
    assert doc["text"] == "标题\n\n第一段\n\n第二段。"

    class Tokens:
        def get_bos_token_id(self):
            return 0

        def encode(self, text, append):
            return list(map(ord, text)) + [append]

    chunks = list(token_windows(doc, Tokens(), window_tokens=5, overlap_tokens=2))
    assert [t for c in chunks for t in c["tokens"][c["context_tokens"]:]] == [*map(ord, doc["text"]), 0]
    assert chunks[0]["document_start"] and chunks[-1]["eos_appended"]
    assert sum(c["document_end"] for c in chunks) == 1
    with pytest.raises(ValueError):
        list(token_windows(doc, Tokens(), window_tokens=2, overlap_tokens=2))


def test_quality_unknown_semantics_and_local_interface():
    row = dict(prompt="茶放在哪儿？", answer="书桌上。")
    score, *_ = Scorer().inspect(row)
    assert score["dimensions"]["qa_relevance"] == "UNKNOWN"
    result, *_ = Scorer(local_model="local-v1", local_scorer=lambda text, pairs: {"qa_relevance": .9},
                         weights={"qa_relevance": 1}).inspect(row)
    assert result["quality_score"] == pytest.approx(.9)
    result, *_ = Scorer().inspect(dict(prompt="你好", answer=""))
    assert result["quality_bucket"] == "E"
    with pytest.raises(ValueError):
        Scorer(weights={"advertising": float("inf")})


def test_review_is_order_independent_for_holdouts_and_retains_agent_alternatives(tmp_path):
    rows = [
        dict(prompt="问题甲？", answer="有", sample_id="train0"),
        dict(prompt="现在能提交吗？", answer="可以", agent_metadata={"environment_sha256": "A"}),
        dict(prompt="现在能提交吗？", answer="可以", agent_metadata={"environment_sha256": "B"}),
        dict(text="这是可重复的样本。"),
        dict(text="这是可重复的样本。"),
    ]
    train = _source(tmp_path, "train", rows)
    dev = _source(tmp_path, "dev", [dict(prompt="问题甲？", answer="无")], split="dev")
    cfg = _json(tmp_path / "registry.json", dict(sources=[train, dev]))
    opts = _json(tmp_path / "review.json", dict(leakage=dict(near_method="off")))
    out = tmp_path / "analysis"
    publish("review", cfg, out, options=opts)
    decisions = _read(out, "decisions.jsonl")
    assert [row["decision"] for row in decisions] == [
        "holdout", "quarantine", "keep", "keep", "keep", "quarantine"]
    assert [row["position"] for row in decisions] == [1, 1, 2, 3, 4, 5]
    assert decisions[2]["cluster"] != decisions[3]["cluster"]
    assert any(row["kind"] == "same_question_different_answer" for row in _read(out, "matches.jsonl"))
    assert Registry.from_manifest(out / "manifest.json").datasets["train"]["split"] == "train"
    with pytest.raises(FileExistsError):
        publish("review", cfg, out, options=opts)
    Path(train["source_path"]).write_text('{"text":"变更"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        Registry.from_manifest(out / "manifest.json")


def test_paragraph_recall_across_stages_and_embedding_candidate(tmp_path):
    a = "红色的小木船沿着溪水向山下漂流，岸边有一只白鹭。"
    b = a.replace("白鹭", "仙鹤")
    dev = _source(tmp_path, "dev", [dict(text=a, embedding=[.5, .1], embedding_model="v1")],
                  split="validation", stage="cpt")
    train = _source(tmp_path, "train", [dict(text=b, embedding=[.5, .1], embedding_model="v1")], stage="base")
    cfg = _json(tmp_path / "registry.json", dict(sources=[train, dev]))
    opts = _json(tmp_path / "review.json", dict(leakage=dict(
        near_method="prefix", near_threshold=.5, semantic_model="v1", semantic_threshold=.9)))
    out = tmp_path / "analysis"
    publish("review", cfg, out, options=opts)
    pairs = _read(out, "matches.jsonl")
    assert any(p["kind"] == "semantic" and p["across_stages"] for p in pairs)
    assert any(p["kind"].startswith("near_") and p["cross_split"] for p in pairs)
    assert _read(out, "decisions.jsonl")[-1]["decision"] == "review"


def test_native_base_conversion_only_uses_selected_training_rows(tmp_path):
    from nanochat.dataset import get_parquet_paths
    from data.parquet.quality import verify_manifest
    import pyarrow.parquet as pq

    sources = [
        _source(tmp_path, "pre", [dict(text="训练文本"), dict(text="留出文本")], stage="base"),
        _source(tmp_path, "dev", [dict(text="留出文本")], stage="base", split="val"),
        _source(tmp_path, "exam", [dict(text="独立终测")], stage="base", split="test"),
    ]
    cfg = _json(tmp_path / "registry.json", dict(sources=sources))
    publish("review", cfg, tmp_path / "review")
    out = tmp_path / "destination"
    publish("base", cfg, out, review_dir=tmp_path / "review", train="pre", validation="dev", test="exam")
    verify_manifest(out / "base", reject_cross_split=True, require_split_identities=False)
    paths = get_parquet_paths("train", out / "base")
    assert pq.read_table(paths, columns=["text"]).column(0).to_pylist() == ["训练文本"]
    assert [row["text"] for row in _read(out / "documents", "test.jsonl")] == ["独立终测"]


@pytest.mark.parametrize("bad", ['{"text":"一","text":"二"}', '{"text":"一","n":NaN}', '{"text":"\\ud800"}'])
def test_invalid_sources_leave_no_published_view(tmp_path, bad):
    source = _source(tmp_path, "train", [])
    Path(source["source_path"]).write_text(bad + "\n", encoding="utf-8")
    cfg = _json(tmp_path / "registry.json", dict(sources=[source]))
    with pytest.raises(ValueError):
        publish("review", cfg, tmp_path / "out")
    assert not (tmp_path / "out").exists()
