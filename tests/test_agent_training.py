"""Offline native tokenizer, real Dense updates, controlled vs free policy evidence."""

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
import runpy
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from nanochat.agent.protocol import serialize
from nanochat.agent.session import Session
from nanochat.checkpoint_manager import build_model, save_checkpoint, load_optimizer_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.rollout import prompt, specification, sample_group, stream_groups
from nanochat.training_routes.admission import SplitGuard
from nanochat.training_routes.agent_curriculum import AgentCurriculum, least_served, read_curriculum
from nanochat.training_routes.agent_examples import bind_task, task_key
from nanochat.training_routes.disk_examples import DiskExamples
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.policy import choose_difficulty
from nanochat.training_routes.sampling import prepare_datasets
from scripts.accept_lccc_resume import compare_state
from test_checkpoint_manager import small_config, make_tokenizer


READ = dict(tool="read", path="a")
CPU = torch.device("cpu")


def task(value, split="train", tag=None):
    tag = tag or value
    env = dict(interactive=True, protocol_version=2, tools=["read"], files={"a": value},
               max_steps=2, goal=dict(answer=value, constraints=dict(steps=[READ_STEP])))
    return dict(prompt=f"读取文件 a。{split}", verifier="agent", environment=env,
                answer=serialize([READ, dict(tool="finish", answer=value)]), sample_id=tag, split=split,
                agent_metadata=dict(split=split, sample_id=tag, difficulty=1, task_family="file",
                                    protocol_version=2, template_version="zh-v2", environment_version="sim-v2"))


READ_STEP = dict(tool="read", arguments=dict(path="a"))


def view(row, mode):
    if mode == "rlvr":
        return row
    actions = json.loads(row["answer"])
    session = Session(row["environment"])
    messages = [dict(role="user", content=row["prompt"])]
    for action in actions:
        reply = serialize(action)
        observation = session.step(reply)
        messages.append(dict(role="assistant", content=reply))
        if not session.done:
            messages.append(dict(role="user", content=observation))
    assert session.passed
    if mode == "distill":
        return dict(messages=messages, agent_metadata=row["agent_metadata"])
    return dict(prompt=messages[:-1], chosen=reply, rejected=serialize(dict(tool="finish", answer="未读取")),
                agent_metadata=row["agent_metadata"])


@pytest.mark.parametrize("storage", ["memory", "disk"])
def test_agent_task_identity(storage):
    tok = make_tokenizer()
    tasks, domains, declared = {}, {}, {}

    def encode(row):
        ex = next(encode_row(row, "rlvr", tok, 512))
        spec = specification(row, "mixed", row["answer"])
        return bind_task(ex, row, spec, tasks, domains, declared)

    with ExitStack() as stack:
        data = DiskExamples(stack) if storage == "disk" else []
        data.extend([encode(task("甲")), encode(task("乙"))])
        with pytest.raises(ValueError, match="Conflicting"):
            encode(task("其他", tag="甲"))
        args = SimpleNamespace(sampler="length", data_guard="dedup", reply_budget=128, group_size=2,
                               rollout_workers=2, steps=4, difficulty_start=1.)
        prepare_datasets({"train": data}, (), args)
        assert len(data) == 2 and prompt(data[0]) == prompt(data[1])
        assert task_key(data[0]) != task_key(data[1])
        assert choose_difficulty(data, random.Random(1), tasks, 1, args, {}).info["sample_id"] in {"甲", "乙"}
        end = tok.encode_special("<|assistant_end|>")

        def controlled(prefix, budget, **kwargs):
            text = tok.decode(prefix)
            if '"data"' not in text:
                assert "甲" not in text and "乙" not in text
                reply = READ
            else:
                assert ("甲" in text) != ("乙" in text)
                reply = dict(tool="finish", answer="甲" if "甲" in text else "乙")
            return iter(tok.encode(serialize(reply))+[end])

        def collect(ex, rng):
            return sample_group(SimpleNamespace(generate=controlled), tok, ex, rng, 512, args, None, False, tasks)

        results = list(stream_groups(list(data), collect, random.Random(33), 2, group_size=args.group_size))
        assert [[r for _, r in group] for group in results] == [[1, 1], [1, 1]]
        assert all(len(seq[0]) == len(seq[1]) for group in results for seq, _ in group)


def test_agent_target_shift_and_split():
    tok = make_tokenizer()
    row = view(task("甲"), "distill")
    row["messages"][1:1] = [dict(role="assistant", content='{"tool":"read"}', train=False),
                            dict(role="user", content='{"error":"MISSING_ARGUMENT"}')]
    ex = next(encode_row(row, "distill", tok, 512))
    [(ids, labels)] = ex
    end = tok.encode_special("<|assistant_end|>")
    active = [t for t in labels if t != -100]
    assert active == tok.encode(serialize(READ))+[end]+tok.encode(serialize(dict(tool="finish", answer="甲")))+[end]
    assert all(labels[i] in (-100, ids[i+1]) for i in range(len(ids)-1))
    stats = ex.info["stats"]
    assert stats["supervised_tokens"] == len(active) == stats["action_tokens"] + stats["answer_tokens"]
    assert stats["argument_tokens"] > 0 and stats["valid_action_count"] == stats["valid_episode_count"] == 1
    assert stats["observation_tokens"] > 0 and stats["masked_tokens"] + len(active) == len(labels)
    pair = view(task("甲"), "dpo")
    a, b = next(encode_row(pair, "dpo", tok, 512))
    assert prompt([a]) == prompt([b])
    for (_, targets), field in zip((a, b), ("chosen", "rejected")):
        assert [t for t in targets if t != -100] == tok.encode(pair[field])+[end]
    guard = SplitGuard("distill")
    guard.check(view(task("甲", "dev"), "distill"), True)
    with pytest.raises(ValueError, match="leakage"):
        guard.check(row, False)
    with pytest.raises(ValueError, match="test"):
        guard.check(view(task("乙", "test"), "distill"), False)


@pytest.fixture
def tiny(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            tok = make_tokenizer()
            cfg = small_config(tok)
            cfg.sequence_len, cfg.compute_dtype = 512, "float32"
            model = GPT(cfg)
            model.init_weights()
            save_checkpoint(tmp_path/"source", 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
            yield tmp_path, tok, model
    finally:
        torch.set_num_threads(threads)


def run_stage(root, mode, output, steps, *, resume=None):
    entry = dict(distill="distill_train", dpo="chat_dpo", rlvr="agent_train")[mode]
    args = [entry, "--source-dir", str(root/"source"), "--source-step=0", "--device=cpu",
            "--output-dir", str(output), "--example-storage=disk", "--cuda-graph=off", "--agent-audit",
            "--save-every=2", f"--steps={steps}", "--seed=42", "--lr=0.001", "--data-guard=reject"]
    for flag, split, values in [("train", "train", ("green", "gold")), ("validation", "dev", ("blue",))]:
        path = root/f"{mode}-{split}.jsonl"
        if not path.exists():
            path.write_text("".join(serialize(view(task(v, split), mode))+"\n" for v in values), encoding="utf-8")
        args += [f"--{flag}", str(path)]
    if mode == "rlvr":
        args += ["--group-size=4", "--reply-budget=96"]
    if resume:
        args += [f"--resume-step={resume}"]
    with patch.object(sys, "argv", args):
        runpy.run_module("scripts."+entry, run_name="__main__")


def records(output, name=None):
    path = output/"agent_updates.jsonl"
    if name and os.getenv("NANOCHAT_AGENT_SMOKE_DIR"):
        folder = Path(os.environ["NANOCHAT_AGENT_SMOKE_DIR"])
        folder.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, folder/f"evidence_{name}.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_updates(log, steps):
    assert len(log) == steps
    for index, row in enumerate(log, 1):
        assert row["update"] == index and row["optimizer_steps"] == 1
        assert math.isfinite(row["loss"]) and row["supervised_tokens"] > 0
        assert all(0 < row[k] < math.inf for k in ("gradient_norm", "parameter_delta"))


def compare_resume(root, mode, name, initial):
    from scripts import stage_train

    full, resumed = root/"full", root/"resumed"
    run_stage(root, mode, full, 4)
    polls = iter([False, False, False, True])

    class Interrupt:
        requested = property(lambda self: next(polls))

        def install(self):
            pass

        def restore(self):
            pass

    with patch.object(stage_train, "StopSignals", Interrupt), pytest.raises(SystemExit) as exc:
        run_stage(root, mode, resumed, 4)
    assert exc.value.code == 130
    assert (resumed/"meta_000002.json").exists()
    run_stage(root, mode, resumed, 4, resume=2)
    expected = records(full, name)
    actual = records(resumed)
    assert_updates(expected, 4)
    assert_updates(actual, 4)
    for a, b in zip(expected, actual):
        for key in ("samples", "loss", "lr", "history_sha256", "gradient_norm", "parameter_delta", "reward_sequence"):
            assert a.get(key) == b.get(key)
    reference, _, _ = build_model(full, 4, CPU, "eval")
    result, _, meta = build_model(resumed, 4, CPU, "eval")
    assert not torch.equal(result.lm_head.weight, initial.lm_head.weight)
    torch.testing.assert_close(result.state_dict(), reference.state_dict(), atol=0, rtol=0)
    opt_a, opt_b = (load_optimizer_checkpoint(folder, 4, CPU) for folder in (full, resumed))
    assert opt_a.pop("agent_audit") == opt_b.pop("agent_audit")
    assert compare_state(opt_a, opt_b)["mismatches"] == []
    assert meta["stage_training"]["agent_audit"]["updates"] == 4
    # Interrupt twice, independently of the periodic step-2 checkpoint.
    twice = root/"twice"
    for start in (None, 1):
        polls = iter([False, True])
        with patch.object(stage_train, "StopSignals", Interrupt), pytest.raises(SystemExit) as exc:
            run_stage(root, mode, twice, 4, resume=start)
        assert exc.value.code == 130
    run_stage(root, mode, twice, 4, resume=2)
    second = records(twice)
    assert_updates(second, 4)
    for a, b, c in zip(expected, actual, second, strict=True):
        for key in ("samples", "loss", "lr", "history_sha256", "gradient_norm", "parameter_delta",
                    "advantage_std", "policy_loss", "kl_loss", "reward_sequence"):
            assert a.get(key) == b.get(key) == c.get(key)
        for episode in zip(*(item.get("rollouts", []) for item in (a, b, c)), strict=True):
            for key in ("identity", "seed", "turns", "replies", "raw_reward", "diagnostics"):
                assert episode[0][key] == episode[1][key] == episode[2][key]
            observations = [[e["observation"] for e in r["events"]] for r in episode]
            assert observations[0] == observations[1] == observations[2]
    final, _, _ = build_model(twice, 4, CPU, "eval")
    torch.testing.assert_close(final.state_dict(), reference.state_dict(), atol=0, rtol=0)
    opt_c = load_optimizer_checkpoint(twice, 4, CPU)
    assert opt_c.pop("agent_audit") == load_optimizer_checkpoint(full, 4, CPU)["agent_audit"]
    assert compare_state(opt_c, opt_a)["mismatches"] == []
    return expected


def test_agent_real_sft_resume(tiny):
    root, _, model = tiny
    log = compare_resume(root, "distill", "sft", model)
    assert all(row["families"]["file"]["answer_tokens"] > 0 for row in log)


def test_agent_real_dpo(tiny):
    root, _, model = tiny
    out = root/"dpo"
    run_stage(root, "dpo", out, 1)
    assert_updates(records(out, "dpo"), 1)
    trained, _, _ = build_model(out, 1, CPU, "eval")
    assert not torch.equal(model.lm_head.weight, trained.lm_head.weight)


def test_agent_controlled_policy_update(tiny):
    root, tok, model = tiny
    replies = iter([True, False, True, False]*12)

    def controlled(self, prefix, budget, *, seed, temperature):
        text = tok.decode(prefix)
        if '"data"' in text:
            color = next(v for v in ("blue", "gold", "green") if v in text)
            action = dict(tool="finish", answer=color if not temperature or next(replies) else "错")
        else:
            action = READ
        return iter(tok.encode(serialize(action))+[tok.encode_special("<|assistant_end|>")])

    with patch.object(GPT, "generate", controlled):
        log = compare_resume(root, "rlvr", "controlled", model)
    assert all(row["successful_rollouts"] == 2 and row["advantage_std"] > 0 for row in log)


def test_agent_free_generation(tiny):
    # The unmodified policy gets the same budget as the controlled one.
    root, _, _ = tiny
    out = root/"free"
    try:
        run_stage(root, "rlvr", out, 1)
    except ValueError as exc:
        assert "No reward variation" in str(exc)
        [record] = records(out, "free")
        assert record["reason"] == "constant_rewards" and not record["optimizer_steps"]
        assert not record["effective_trajectories"] and record["reward_std"] == 0
        assert not list(out.glob("meta_*.json"))
    else:
        [record] = records(out, "free")
        assert_updates([record], 1)
        assert record["reward_std"] > 0 and record["effective_trajectories"] > 0
        assert (out/"meta_000001.json").exists()
    assert len(record["rollouts"]) == record["successful_rollouts"] + record["failed_rollouts"] == 4
    assert all(r["replies"][0]["ids"] for r in record["rollouts"])


def test_agent_dev_promotion_and_token_shares(tmp_path):
    from nanochat.training_routes.agent_examples import StageExample
    path = tmp_path/"curriculum.json"
    path.write_text(json.dumps(dict(phases=[dict(start_step=1, levels={"0": 1, "1": 2})],
                                     dev=dict(every=1, initial_level=0, threshold=.6))), encoding="utf-8")
    dataset = [StageExample([], dict(level=i, family=str(i))) for i in range(2)]
    c = AgentCurriculum(read_curriculum(path, 2, "rlvr"), {"train": dataset})
    ex, draw = c.draw("train", dataset, random.Random(7), 1)
    assert ex.info["level"] == 0
    c.record([draw], [32], [False])
    c.promote(1, lambda: {"validation": {"verified_accuracy": .5}})
    assert c.state["level"] == 0
    c.promote(2, lambda: {"validation": {"verified_accuracy": .6}})
    assert c.state["level"] == 1
    assert least_served(["train", "general"], [20, 80], dict(train=25, general=75)) == "general"


def test_agent_pipeline_plan_and_pin(tiny):
    from scripts.agent_pipeline import options
    from nanochat.agent.pipeline import compile_plan, encode_json, fingerprint
    from scripts.stage_pipeline import read_manifest

    root, _, _ = tiny
    data, output = root/"bundle", root/"run"
    config = json.loads(Path("configs/training/agent_tool_smoke.json").read_text(encoding="utf-8"))
    config["resources"]["cpu"]["sequence_length"] = 512
    recipe = root/"recipe.json"
    recipe.write_bytes(encode_json(config))
    files = {}
    for folder, mode in (("sft", "distill"), ("kd", "distill"), ("dpo", "dpo"), ("agent", "rlvr")):
        (data/folder).mkdir(parents=True)
        for split, color in (("train", "green"), ("dev", "blue")):
            name = f"{folder}/{split}.jsonl"
            (data/name).write_text(serialize(view(task(color, split), mode))+"\n", encoding="utf-8")
            files[name] = fingerprint(data/name)
    (data/"manifest.json").write_bytes(encode_json(dict(format="agent-zh-v2", files=files)))
    args = options(["--config", str(recipe), "--source-dir", str(root/"source"), "--source-step=0",
                    "--data", str(data), "--output-dir", str(output), "--dry-run", "--stages",
                    "agent_sft", "agent_kd", "agent_dpo", "agent_rlvr", "agent_evaluation"])
    plan, extras, preview = compile_plan(args)
    assert not extras and not output.exists()
    assert preview["stages"][0]["estimated_supervised_tokens"] > 0
    assert preview["stages"][-1]["effective_tokens"] is None
    assert len(preview["evaluations"]) == 1
    planned = root/"native.json"
    planned.write_bytes(encode_json(plan))
    source, stages = read_manifest(planned)
    assert source["dir"] == str((root/"source").resolve())
    assert [s["mode"] for s in stages] == ["distill", "distill", "dpo", "rlvr"]
    assert all("--agent-audit" in s["args"] for s in stages)
    with (data/"sft/train.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="modified"):
        compile_plan(args)


def test_agent_journal_restore_preserves_uncommitted_attempt(tmp_path):
    from nanochat.training_routes.agent_audit import AgentAudit
    log = AgentAudit(SimpleNamespace(output_dir=tmp_path), "rlvr", CPU)
    first = serialize(dict(update=1, optimizer_steps=1, history_sha256="saved"))+"\n"
    log.state["history_sha256"] = "saved"
    original = first + '{"update":2'
    log.path.write_text(original, encoding="utf-8")
    log.open_log(1)
    assert log.path.read_text(encoding="utf-8") == first
    [archived] = tmp_path.glob("agent_attempt_*.jsonl")
    assert archived.read_text(encoding="utf-8") == original
