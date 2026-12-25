"""Pending WSL checks for the offline Chinese knowledge/search/citation curriculum."""
import json
import random
from dataclasses import replace

import pytest

from advanced_llm import web
from data.zh_skills.curriculum import Scenario, SPLITS
from data.zh_skills.retrieval import citation, knowledge, score, search
from nanochat.agent.offline_search import Passage, rerank, retrieve, snapshot_passages


def scene(index=0, split="train"):
    return Scenario(split, index, random.Random(f"{split}-{index}"), 5, 4, 5, 32, 1, 999)


@pytest.mark.parametrize("generate", [knowledge, search, citation])
def test_split_prompts_and_reward_pairs(generate):
    seen = {}
    for split in SPLITS:
        prompts = set()
        for i in range(64):
            rows = generate(scene(i, split))
            assert rows == generate(scene(i, split))
            for row in rows:
                rubric = json.loads(json.dumps(row["rubric"]))
                messages = row["messages"]
                for m in messages[:-1:2]:
                    assert seen.setdefault(m["content"], split) == split
                prompt = tuple(m["content"] for m in messages[:-1])
                assert prompt not in prompts
                prompts.add(prompt)
                assert score(rubric, messages[-1]["content"])["reward"] == 1
                assert score(rubric, row["rejected"])["reward"] == 0
                assert score(rubric, "")["reward"] == 0


def test_time_windows_retrieval_and_source_priority():
    current = Passage("A.1", "南山站　值班表", "2025-09-01", "2025-09-30", True)
    former = replace(current, ref="B.1", since="2025-06-01", until="2025-08-31")
    mirror = replace(current, ref="C.1", official=False)
    pending = replace(current, ref="D.1", since="2025-09-02")
    partial = replace(current, ref="E.1", text="南山路")
    assert current.status(current.until) == current.status(current.since) == "有效"
    assert former.status(current.since) == "过期"
    assert pending.status(current.since) == "未生效"
    assert mirror.status(current.since) == "未经核实"
    query = "南山站 值班表"
    candidates = retrieve([partial, pending, mirror, former, current], query)
    assert candidates[-1] == partial
    assert rerank(candidates, query, current.since) == [current, former, pending, mirror]
    assert retrieve([current], "天气") == []
    for invalid in ["", "x" * 257, "词 " * 17]:
        with pytest.raises(ValueError):
            retrieve([current], invalid)
    with pytest.raises(ValueError):
        retrieve([current, current], query)
    with pytest.raises(ValueError):
        retrieve([current], query, k=True)
    with pytest.raises(ValueError):
        replace(current, until="2024-02-30")
    with pytest.raises(ValueError):
        replace(current, since="2025-10-01")


def test_allowlisted_snapshot_blocks(tmp_path):
    (tmp_path / "a.html").write_text("<main><p>站长</p><p>位置：北馆</p></main>", encoding="utf8")
    (tmp_path / "b.txt").write_text("另一分区", encoding="utf8")
    manifest = tmp_path / "manifest.json"
    sources = [dict(id=key, file=name, url=f"https://library.example/{key}")
               for key, name in (("A", "a.html"), ("B", "b.txt"), ("M", "a.html"))]
    manifest.write_text(json.dumps(dict(sources=sources)), encoding="utf8")
    collection = web.collect(manifest)
    window = ("2025-11-01", "2025-11-30", True)
    pages = snapshot_passages(collection, {"A": window})
    assert [p.ref for p in pages] == ["A.1", "A.2"]
    assert pages[1].text == web.locate(collection, "A.2")["text"] == "位置：北馆"
    with pytest.raises(ValueError, match="mirror"):
        snapshot_passages(collection, {"M": window})
    collection["documents"][collection["sources"]["A"]["document_id"]]["text"] = "changed"
    with pytest.raises(ValueError, match="Changed"):
        snapshot_passages(collection, {"A": window})


def test_multi_hop_queries_ranking_and_evidence():
    _, initial, recall, ranking, followup, answer = search(scene())
    code, field = followup["messages"][-1]["content"].split()
    assert code not in initial["messages"][0]["content"]
    assert code in followup["messages"][0]["content"]
    assert score(followup["rubric"], f"{field} {code}")["reward"] == 1
    ids = json.loads(ranking["messages"][-1]["content"])
    assert score(recall["rubric"], json.dumps(ids[::-1]))["reward"] == 1
    assert score(recall["rubric"], json.dumps(ids + ids[:1]))["reward"] == 0
    assert score(ranking["rubric"], json.dumps(ids[::-1]))["top1"] == 0
    response = json.loads(answer["messages"][-1]["content"])
    response["citations"][1] = ids[1]
    result = score(answer["rubric"], json.dumps(response))
    assert result["answer"] == 1 and result["evidence"] == result["reward"] == 0


@pytest.mark.parametrize(("index", "state", "count"), [(0, "确认", 1), (1, "资料不足", 0), (2, "冲突", 2)])
def test_citation_support_checks(index, state, count):
    _, row = citation(scene(index))
    rubric = row["rubric"]
    answer = json.loads(row["messages"][-1]["content"])
    assert answer["state"] == state and len(answer["citations"]) == count
    if count:
        answer["citations"][0]["quote"] += "（补充）"
    else:
        answer["citations"].append({"ref": "虚构.1", "quote": "资料不足"})
    for bad in [json.dumps(answer), "{}", '{"answer":0,"answer":1}', '{"answer":NaN}',
                "[]" * 5000, '{"a":"\\ud800"}']:
        assert score(rubric, bad)["reward"] == 0
