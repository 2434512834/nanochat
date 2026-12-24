import json
from pathlib import Path
import sys

import pytest
from eval import run_matrix as matrix, strict


def test_full_lifecycle(tmp_path, monkeypatch):
    policy = strict.read(Path("eval/strict_policy.json"))
    monkeypatch.setattr(strict, "verify", lambda entry: None)
    entry = dict(checkpoint_id="A",step=1,dir="mock")
    strict.publish(tmp_path/"training_candidates.json",dict(
        policy=policy,training_probes=["a"*64],candidates=[entry]))
    inventory = tmp_path/"training.sha256"
    inventory.write_text("b"*64+"\n")
    runner = tmp_path/"adapter.py"
    runner.write_text("import json,sys\nr=json.load(sys.stdin)\n"
                      "r['scores']=dict.fromkeys(r['sample_hashes'],1.0)\n"
                      "json.dump(r,open(sys.argv[1],'x'))\n")
    monkeypatch.setattr(matrix.cap,"language",lambda *a:dict(bpb=1,validation_loss=1))

    def config(split):
        metrics = {}
        for name,rule in policy["metrics"].items():
            data = tmp_path/(split+name+".jsonl")
            field = "text" if name in matrix.cap.LOWER else "prompt"
            data.write_text("".join(json.dumps({field:f"{split}-{name}-{i}"})+"\n"
                                    for i in range(rule["min_samples"])))
            cfg = (dict(type="language",corpus=str(data),window=64) if field=="text" else
                   dict(type="runner",argv=[sys.executable,str(runner)],dataset=str(data)))
            metrics[name] = dict(cfg,protocol=rule["protocol"],sha256=matrix.cap.sha256_file(data))
        return dict(split=split,metrics=metrics)

    dev = config("dev")
    reports = matrix.run(tmp_path,dev,"dev")
    assert len(strict.read(reports/"A.json")["results"]) == 22
    assert matrix.run(tmp_path,dev,"dev") == reports
    strict.select(tmp_path,reports,inventory)
    with pytest.raises(ValueError,match="frozen"):
        matrix.run(tmp_path,dev,"dev")
    final = dict(dev, split="final")
    with pytest.raises(ValueError, match="overlap"):
        matrix.run(tmp_path,final,"final")
    assert not (tmp_path/"matrix-final").exists()
    final = config("final")
    matrix.run(tmp_path,final,"final")
    assert len(strict.read(tmp_path/"final.json")["results"]) == 22
    with pytest.raises(ValueError,match="frozen"):
        matrix.run(tmp_path,final,"final")

