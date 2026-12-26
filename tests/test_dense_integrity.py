import json
from pathlib import Path
import subprocess

import pytest
import yaml

from nanochat.checkpoint_resume import validate_base_lr_schedule
from eval.fixed_scoring import load_suite, sha256_file
from scripts.chat_sft_core import ConversationPacker
from scripts.dense_budget import capacity, check_a800_window
from scripts.sft_admission import reject_rendered_overlap
from tasks.lccc import classify_lccc_turns


@pytest.mark.parametrize("key,value", [
    ("warmup_steps", 3), ("warmup_steps", True), ("warmdown_ratio", .75),
    ("warmdown_ratio", float("nan")), ("final_lr_frac", .95), ("final_lr_frac", float("inf")),
])
def test_lr_conflict(key, value):
    frozen = dict(warmup_steps=1, warmdown_ratio=.5, final_lr_frac=.05)
    validate_base_lr_schedule(frozen, frozen.copy())
    for left, right in [(frozen, dict(frozen, **{key: value})), (dict(frozen, **{key: value}), frozen)]:
        with pytest.raises(ValueError, match=key):
            validate_base_lr_schedule(left, right)


@pytest.mark.parametrize("key", ["warmup_steps", "warmdown_ratio", "final_lr_frac"])
def test_lr_metadata_requires_both_copies(key):
    complete = dict(warmup_steps=0, warmdown_ratio=1., final_lr_frac=0.)
    validate_base_lr_schedule(complete, complete.copy())
    missing = complete.copy()
    del missing[key]
    for left, right in [(complete, missing), (missing, complete)]:
        with pytest.raises(ValueError, match=key):
            validate_base_lr_schedule(left, right)


def test_rendered_split_checks():
    def pack(*rows):
        def render(row):
            text = "".join(m["content"] for m in classify_lccc_turns(row)["messages"])
            ids = [0, *map(ord, text)]
            return ids, [0] + [1] * len(text)
        return ConversationPacker(rows, render, 0, 64, 1)

    pair = ["一加一等于几", "答案是二"]
    val = pack(pair)
    other = ["星期几", "周二"]
    train = pack(other, pair + ["为什么呢"])
    reject_rendered_overlap(train, val, 0, 2)
    with pytest.raises(ValueError, match="rendered SFT overlap"):
        reject_rendered_overlap(train, val, 1, 2)
    with pytest.raises(ValueError, match="test"):
        reject_rendered_overlap(pack(other), val, test=pack(pair))


def test_checkpoint_capacity():
    config = yaml.safe_load(Path("runs/4060.yaml").read_bytes())
    plan = capacity(config, 5000, 200, 50 << 30)
    assert plan[:2] == (313, 17)
    # Count all potential SFT bests even when they fall between periodic saves.
    assert plan[3] == 16 + 12 + 100 + 4
    assert plan[-1] == (4 << 30) + plan[3] * (20 * plan[2] + (32 << 20))
    assert capacity(config, 5000, 200, plan[-1]) == plan
    with pytest.raises(ValueError, match="checkpoint plan"):
        capacity(config, 5000, 200, plan[-1] - 1)


@pytest.mark.parametrize("base,sft", [(0, 1), (1, -1), (True, 1), (1, 1.5)])
def test_bad_step_counts_cannot_reduce_disk_reservation(base, sft):
    with pytest.raises(ValueError, match="positive integer"):
        capacity({}, base, sft, 50 << 30)


def test_dense_defaults_and_short_run():
    from nanochat.training_config import head_layout
    config = yaml.safe_load(Path("runs/4060.yaml").read_bytes())
    model = config["model"]
    assert config["tokenizer"]["vocab_size"] == 13000
    assert (model["attention"], model["ffn_activation"], model["context"]) == ("gqa-2", "swiglu", 1024)
    assert head_layout(model["depth"], model["aspect_ratio"], model["head_dim"], 2) == (256, 4, 2)
    assert capacity(config, 20, 8, 50 << 30)[:2] == (5, 2)


@pytest.mark.parametrize("step_ms,steps,expected", [
    ("1800", "200", "quality policy"),
    ("1801", "200", "Projected steps exceed"),
    ("1800", "2001", "Projected steps exceed"),
    ("", "200", "A800_STEP_MS"),
])
def test_a800_launcher_measured_time_gate(step_ms, steps, expected):
    # The exact boundary must reach formal admission. No real data or GPU is needed.
    result = subprocess.run(["bash", "runs/a800_dense_6h.sh"], capture_output=True, text=True,
                            env={"PATH": "/usr/bin:/bin", "A800_STEP_MS": step_ms, "SFT_STEPS": steps},
                            timeout=15)
    assert result.returncode != 0 and expected in result.stderr


def test_a800_infeasible(tmp_path):
    from test_formal_stages import example
    config = example(tmp_path, device="a800")
    with pytest.raises(ValueError, match="query projections"):
        check_a800_window(config)
    config["template"]["base_input_tokens"] = 262144
    check_a800_window(config)


def test_lifecycle_dpo_cannot_pass_with_only_one_or_two_wins(tmp_path):
    from eval.promotion import GateRejected, enforce_gates
    from scripts.lifecycle_smoke import fixture
    from scripts.stage_pipeline import read_manifest

    stage, = (s for s in fixture(tmp_path)["stages"] if s["mode"] == "dpo")
    stage.update(name="dpo", output_dir=str(tmp_path / "candidate"))
    manifest = tmp_path / "pipeline.json"
    manifest.write_text(json.dumps(dict(version=1, profile="formal", stages=[stage],
                                        source=dict(dir=str(tmp_path / "source"), step=1))))
    gates = read_manifest(manifest)[1][0]["gates"]
    for count in (1, 2, 3):
        metrics = dict(loss=.69, preference_count=count, preference_decisive_count=count,
                       preference_win_rate=1., preference_tie_rate=0.)
        training = dict(after=dict(validation=metrics))
        if count < 3:
            with pytest.raises(GateRejected, match="preference_decisive_count"):
                enforce_gates("dpo", training, gates)
        else:
            enforce_gates("dpo", training, gates)


def test_chinese_transfer_suite():
    suite = Path("eval/zh_transfer_dev_v1.jsonl")
    cases, _ = load_suite(suite, expected_sha256=sha256_file(suite))
    assert len(cases) == 24 and len({case["domain"] for case in cases}) == 6
