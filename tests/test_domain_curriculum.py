import json
import pytest
from pathlib import Path

from nanochat.agent.session import verify_actions
from nanochat.reasoning.scaling import Policy, search
from nanochat.reasoning.tasks import read_tasks, isolated, accepted
from scripts.reasoning_curriculum import generate, project
from scripts.reasoning_search import evaluate
from scripts.training_cycle import validate


def test_curriculum(tmp_path):
    root = tmp_path / "pilot"
    generate(root, 4)
    splits = [read_tasks(root/f"{s}.jsonl",s) for s in ("train","validation","dev","test","calibration")]
    isolated(*splits)
    for rows in splits:
        assert len(rows) == 16
        for row in rows:
            answer = json.loads(row["answer"])
            if row["verifier"] == "calculation":
                answer["steps"][0] += 1
            elif row["verifier"] == "evidence":
                answer["citations"] = ["wrong"]
            else:
                answer.clear()
            assert not accepted(row, json.dumps(answer))


def test_project():
    row = project(1)
    env = row["environment"]
    actions = json.loads(row["answer"])
    assert verify_actions(actions, env)
    assert not verify_actions(actions[:-2] + actions[-1:], env)
    # Move the offset to the wrong file. The end-to-end result still matches.
    actions[2]["new"] = "x + 4"
    actions[3]["new"] = "(x - 1) * 3"
    assert not verify_actions(actions, env)
    actions[2]["new"] = "6"
    assert not verify_actions(actions, env)
    assert not verify_actions([dict(tool="finish")], env)


def test_agreement():
    result = search("hard",lambda *args: ("x",2),Policy(consensus=3),difficulty=.9)
    assert result["attempts"] == 3
    assert search("hard",lambda *args: ("x",2),Policy(consensus=3),difficulty=.9,
                  explore=True)["attempts"] == 5
    metrics = evaluate([dict(prompt="hard", answer="y", verifier="exact")], [result])
    from scripts.reasoning_search import calibrate
    assert calibrate(metrics, [result])[0]["agreement"] == 1/3
    assert result["agreement"] == 1
    assert metrics["calibration"]["brier"] == metrics["calibration"]["ece"] == 1


def test_million():
    stages = validate(json.loads(Path("configs/training/context_million.json").read_bytes()))
    assert "--extend-context-to=1048576" in stages[-1]["args"]


@pytest.mark.parametrize("unfinished",[True,False])
def test_retry_training_only(tmp_path, monkeypatch, unfinished):
    from scripts import self_improve as loop
    cfg = dict(source=dict(dir="model", step=0), run_dir=str(tmp_path/"rounds"),
               steps=1, rounds=1, retry_failed=True)
    for key in ("train", "validation", "dev", "test"):
        cfg[key] = str(tmp_path/key)
        loop.write_rows(Path(cfg[key]), [dict(prompt=key, answer="gold", verifier="exact")])
    retries = []
    def predict(src, rows, *args, **kwargs):
        prompt = rows[0]["prompt"]
        if "未通过验证" in prompt:
            retries.append(prompt)
        answer = "gold" if src["step"] or prompt in retries else "bad"
        return [dict(first=answer,answer=answer,tokens=2,attempts=1,
                     difficulty=.8,samples=[] if unfinished and prompt=="train" else [dict(text=answer)])]
    monkeypatch.setattr(loop,"source_id",lambda s:dict(s,checkpoint_id=str(s["step"])))
    monkeypatch.setattr(loop,"generate_batch",predict)
    monkeypatch.setattr(loop,"run_pipeline",lambda path:None)
    assert loop.run(cfg)["source"]["step"] == 1
    assert json.loads((tmp_path/"rounds/round-0/mining.json").read_bytes())["corrections"]["verified"] == 1
    assert len(retries) == 1 and retries[0].startswith("train") and "gold" not in retries[0]
