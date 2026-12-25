import json

import pytest

from eval.promotion import improves
from scripts import launch_text
from scripts.mid_train import ORDER, compile_plan


@pytest.mark.parametrize("bad", [
    dict(count=0), dict(count=True), dict(accuracy=True), dict(domains={"copy": True}),
    dict(accuracy=float("nan")), dict(domains={"copy": float("inf")}),
])
def test_repair_rejects_invalid_metrics(bad):
    old = dict(count=1, accuracy=0, domains={"copy": 0})
    new = dict(count=1, accuracy=1, domains={"copy": 1})
    with pytest.raises(ValueError):
        improves(new | bad, old)
    with pytest.raises(ValueError):
        improves(new, old | bad)


def test_mid_budget_resolves_and_rejects_overrides(tmp_path, capsys):
    path = tmp_path / "budget.json"
    budgets = {name: dict(target=1025, targets_per_window=128, global_windows=4) for name in ORDER}
    path.write_text(json.dumps(budgets))
    launch_text.main(["a800", "--no-teacher", "--plan", "--mid-budget", str(path)])
    mid = json.loads(capsys.readouterr().out)["mid_training"]
    assert all(stage["steps"] == 3 for stage in mid["stages"])
    mid["processes"] = 2
    for stage in compile_plan(mid, tmp_path)["stages"]:
        args = stage["args"]
        assert args[args.index("--accumulation-steps") + 1] == "2"
        assert args[args.index("--min-supervised-tokens") + 1] == "1025"
    for key, bad in [("target", True), ("target", 0), ("targets_per_window", 1025), ("global_windows", 3)]:
        broken = json.loads(json.dumps(mid))
        broken["supervision_budget"]["knowledge"][key] = bad
        with pytest.raises(ValueError):
            compile_plan(broken, tmp_path)
    mid["runtime_args"].append("--accumulation-steps=1")
    with pytest.raises(ValueError, match="conflicts"):
        compile_plan(mid, tmp_path)
