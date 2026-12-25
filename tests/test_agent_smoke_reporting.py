"""Exercise reporting with synthetic event records, without starting another worker."""
import json
from importlib import import_module

import pytest

from scripts.agent_smoke import _evidence, _outcomes


@pytest.mark.parametrize("command", ["agent_eval", "agent_chat", "agent_smoke", "agent_data", "agent_pipeline"])
def test_new_agent_cli_help_does_not_start_work(command, capsys):
    with pytest.raises(SystemExit) as result:
        import_module("scripts." + command).main(["--help"])
    assert result.value.code == 0
    assert "--help" in capsys.readouterr().out


def test_partial_execution_and_teardown_are_never_passed():
    events = [{"collected": ["good", "partial", "failed", "missing", "skip", "bad_teardown"]}]
    for node in ("good", "partial", "failed", "skip", "bad_teardown"):
        for phase in ("setup", "call", "teardown"):
            outcome = "passed"
            if (node, phase) in {("failed", "call"), ("bad_teardown", "teardown")}:
                outcome = "failed"
            if node == "skip" and phase == "call":
                outcome = "skipped"
            if node == "partial" and phase == "teardown":
                break
            events.append(dict(node=node, when=phase, outcome=outcome, seconds=.1, reason=""))
    assert {case["node"]: case["status"] for case in _outcomes(events)} == {
        "good": "PASS", "partial": "BLOCKED", "failed": "FAIL", "missing": "BLOCKED",
        "skip": "SKIPPED", "bad_teardown": "BLOCKED",
    }


def test_real_update_evidence_scored_separately_from_successful_assertions(tmp_path):
    step = dict(mode="distill", update=1, optimizer_steps=1, gradient_norm=.2, parameter_delta=.1,
                loss=3., supervised_tokens=5)
    (tmp_path / "evidence_sft.jsonl").write_text(json.dumps(step))
    (tmp_path / "evidence_free.jsonl").write_text(json.dumps(
        dict(mode="rlvr", update=1, optimizer_steps=0, reason="constant_rewards",
             nonconstant_reward_groups=0, rollouts=[{"raw_reward": 0.}, {"raw_reward": 0.}])))
    (tmp_path / "evidence_dpo.jsonl").write_text(json.dumps(dict(step, mode="dpo", gradient_norm=0.)))
    assert {key: value["status"] for key, value in _evidence(tmp_path).items()} == {
        "evidence_sft.jsonl": "PASS", "evidence_free.jsonl": "SKIPPED",
        "evidence_dpo.jsonl": "FAIL", "evidence_controlled.jsonl": "BLOCKED",
    }
