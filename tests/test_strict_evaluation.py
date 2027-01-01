from pathlib import Path

import pytest

from eval import strict
from scripts import training_cycle as cycle


def policy():
    return strict.read(Path("eval/strict_policy.json"))


def test_training_probes_cover_the_same_fields_as_inventory(tmp_path):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from nanochat.training_routes.admission import prompt_key

    row = dict(messages=[dict(role="user", content=[dict(text="甲"), dict(text="乙")])],
               prompt="丙", text="文档", turns=["丁", "答案", "戊"])
    source, shard = tmp_path / "mixed.jsonl", tmp_path / "mixed.parquet"
    source.write_text(json.dumps(row), encoding="utf8")
    pq.write_table(pa.Table.from_pylist([row]), shard)
    expected = [prompt_key(t).hex() for t in ("甲乙", "丙", "文档", "丁", "戊")]
    assert list(strict.inventory_keys([source])) == list(strict.inventory_keys([shard])) == expected
    stages = [dict(mode="dpo", args=["--train", str(source), "--validation", str(source)])]
    probes = strict.training_hashes(stages, [], None, None)
    assert probes == sorted(expected)
    inventory = tmp_path / "training.sha256"
    inventory.write_text("a" * 64 + "\n", encoding="ascii")
    with pytest.raises(ValueError, match="overlap training probes"):
        strict.check_split(tmp_path, dict(training_probes=probes), inventory, {expected[-1]}, final=False)


def test_inventory_rejects_unscannable_row_and_can_retry(tmp_path, monkeypatch):
    import sys
    source = tmp_path / "training.jsonl"
    good = '{"text":"document"}\n'
    source.write_text(good + '\n{"messages":[{"role":"assistant","content":"reply"}]}', encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["eval.strict", str(tmp_path), "inventory", str(source)])
    with pytest.raises(ValueError, match="training.jsonl:3: No auditable"):
        strict.main()
    output = tmp_path / "training.sha256"
    assert not output.exists()
    source.write_text(good, encoding="utf8")
    strict.main()
    assert output.read_text().splitlines() == list(strict.inventory_keys([source]))


def test_strict_configuration():
    spec = strict.read(Path("configs/training/strict_cycle.json"))
    cycle.validate(spec)
    assert len(strict.validate_policy(policy())) == 22
    spec["evaluations"][0]["min_accuracy"] = 0
    with pytest.raises(ValueError, match="positive"):
        cycle.validate(spec)
    spec["evaluations"][0]["min_accuracy"] = .5
    spec["self_improve"]["test"] = "forbidden"
    with pytest.raises(ValueError, match="separate"):
        cycle.validate(spec)
    cfg = policy()
    cfg["metrics"]["aime"]["floor"] = 0
    with pytest.raises(ValueError):
        strict.validate_policy(cfg)


def report(uid, split="dev", score=.9):
    rows = {}
    for name, cfg in policy()["metrics"].items():
        total = cfg["min_samples"]
        rows[name] = dict(total=total, score=1. if name in strict.LOWER else score,
                          protocol=cfg["protocol"], dataset_sha256=strict.digest([name,split]),
                          sample_hashes=[strict.digest([split,name,i]) for i in range(total)])
    return dict(checkpoint_id=uid, split=split, results=rows)


def test_freeze_and_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(strict, "verify", lambda entry: None)
    inventory = tmp_path/"inputs.json"
    inventory.write_text(strict.digest(["dev","math",0])+"\n")
    strict.publish(tmp_path/"training_candidates.json",
                   dict(candidates=[dict(checkpoint_id=u) for u in ("A","B","C")],
                        training_probes=["b"*64], policy=policy()))
    for uid, score in zip("ABC", [.88,.91,.99]):
        data = report(uid,score=score)
        if uid == "C":
            data["results"]["aime"]["score"] = .87
        strict.publish(tmp_path/(uid+".json"),data)
    with pytest.raises(ValueError, match="overlap training inventory"):
        strict.select(tmp_path,tmp_path,inventory)
    assert not (tmp_path/"selection.json").exists()
    inventory.write_text(strict.digest(["train","math",0])+"\n")
    candidates = strict.read(tmp_path/"training_candidates.json")
    strict.publish(tmp_path/"training_candidates.json",
                   dict(candidates, training_probes=[strict.digest(["dev","math",0])]))
    with pytest.raises(ValueError, match="overlap training probes"):
        strict.select(tmp_path,tmp_path,inventory)
    strict.publish(tmp_path/"training_candidates.json", candidates)
    lock = strict.select(tmp_path,tmp_path,inventory)
    assert lock["selected"]["checkpoint_id"] == "B"
    with pytest.raises(ValueError, match="already frozen"):
        strict.select(tmp_path,tmp_path,inventory)
    with pytest.raises(ValueError, match="cannot resume"):
        cycle.run_cycle(dict(run_dir=str(tmp_path),stages=[dict(mode="tokenizer"),dict(mode="base",steps=1)],
                             evaluations=[dict(min_accuracy=.5,max_drop=.02)]), None,None,ValueError)
    snapshot = (tmp_path/"selection.json").read_bytes()
    path = tmp_path/"sealed.json"
    held = dict(report("B","dev",0), split="final", selection_id=lock["selection_id"])
    for invalid in (dict(held,checkpoint_id="A"), dict(held,split="dev"), dict(held,selection_id="old")):
        strict.publish(path,invalid)
        with pytest.raises(ValueError):
            strict.final(tmp_path,path)
    strict.publish(path,held)
    inventory.write_text("c"*64+"\n")
    with pytest.raises(ValueError, match="inventory changed"):
        strict.final(tmp_path,path)
    inventory.write_text(strict.digest(["train","math",0])+"\n")
    with pytest.raises(ValueError, match="overlap training probes or development"):
        strict.final(tmp_path,path)
    for key in ("b"*64, strict.digest(["dev","aime",0]), strict.digest(["train","math",0])):
        overlap = dict(report("B","final",0), selection_id=lock["selection_id"])
        overlap["results"]["math"]["sample_hashes"][0] = key
        strict.publish(path,overlap)
        with pytest.raises(ValueError, match="overlap"):
            strict.final(tmp_path,path)
        assert not (tmp_path/"final.json").exists()
    strict.publish(path, dict(report("B","final",0), selection_id=lock["selection_id"]))
    exclusions = tmp_path/"selection_exclusions.json"
    original = strict.read(exclusions)
    strict.publish(exclusions,original[1:])
    with pytest.raises(ValueError, match="exclusions changed"):
        strict.final(tmp_path,path)
    strict.publish(exclusions,original)
    result = strict.final(tmp_path,path)
    assert result["results"]["aime"]["score"] == 0 and "passed" not in result
    assert (tmp_path/"selection.json").read_bytes() == snapshot
    with pytest.raises(ValueError, match="already recorded"):
        strict.final(tmp_path,path)


def test_invalid_reports():
    data = report("test")
    cfg = policy()["metrics"]
    check = lambda: strict.inspect_report(data,cfg,"test","dev")
    row = data["results"]["math"]
    row["sample_hashes"][0] = row["sample_hashes"][1]
    with pytest.raises(ValueError, match="Duplicate"):
        check()
    row["sample_hashes"].pop(0)
    row["total"] -= 1
    with pytest.raises(ValueError, match="Insufficient"):
        check()
    del data["results"]["math"]
    with pytest.raises(ValueError, match="incomplete"):
        check()



def test_strict_training_pool(tmp_path, monkeypatch):
    from test_checkpoint_manager import make_tokenizer
    import nanochat.tokenizer
    monkeypatch.setattr(nanochat.tokenizer, "get_tokenizer", make_tokenizer)
    monkeypatch.setattr(cycle,"execute",lambda *args:None)
    monkeypatch.setattr(cycle,"train_direct",lambda *args:None)
    monkeypatch.setattr(cycle,"_verify_candidate_checkpoint",lambda *a,**kw:dict(checkpoint_id="base"))
    def evaluate(*args):
        path = args[-1]/"report.json"
        strict.publish(path,dict(scoring=dict(normalized=dict(overall=dict(accuracy=.8)))))
        return path
    spec = strict.read(Path("configs/training/strict_cycle.json"))
    root = tmp_path/"run"
    spec = {k:spec[k] for k in ("evaluations","strict_policy","version")}
    spec.update(run_dir=str(root),stages=[dict(mode="tokenizer"),dict(mode="base",steps=1)])
    cycle.run_cycle(spec,None,evaluate,ValueError)
    pool = strict.read(root/"training_candidates.json")
    assert pool["training_probes"] and pool["candidates"][0]["checkpoint_id"] == "base"
    assert not (root/"selection.json").exists()
    path = tmp_path/"data.jsonl"
    path.write_text('{"text":"hello  world"}')
    from nanochat.training_routes.admission import prompt_key
    assert list(strict.inventory_keys([path])) == [prompt_key("hello world").hex()]


def test_collect_dev(tmp_path, monkeypatch):
    from eval.collect_dev import collect
    monkeypatch.setattr(strict, "verify", lambda entry: None)
    strict.publish(tmp_path/"training_candidates.json",dict(
        policy=policy(),training_probes=["a"*64],candidates=[dict(checkpoint_id="A")]))
    (tmp_path/"training.sha256").write_text("b"*64+"\n")
    source = tmp_path/"parts"
    dest = tmp_path/"reports"
    (source/"A").mkdir(parents=True)
    assert len(collect(tmp_path,source,dest)["A"]) == 22
    full = report("A")
    for name,row in full["results"].items():
        strict.publish(source/"A"/(name+".json"),dict(full,results={name:row}))
    (tmp_path/"training.sha256").write_text(full["results"]["aime"]["sample_hashes"][0]+"\n")
    with pytest.raises(ValueError, match="overlap training inventory"):
        collect(tmp_path,source,dest)
    assert not (dest/"A.json").exists()
    (tmp_path/"training.sha256").write_text("b"*64+"\n")
    assert collect(tmp_path,source,dest) == {}
    assert strict.read(dest/"A.json")==full
    strict.publish(tmp_path/"selection.json",{})
    with pytest.raises(ValueError,match="frozen"):
        collect(tmp_path,source,dest)
