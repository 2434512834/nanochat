"""Independent deterministic probes for Phase 12. No answer is injected into the GPT."""
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch

from data.agent_zh.generation import generate
from data.agent_zh.scenes import EXTENDED
from data.agent_zh.views import preferences, reference
from nanochat.agent.evaluation import evaluate
from nanochat.agent.protocol import public_prompt
from nanochat.gpt import GPT
from nanochat.rollout import sample_group, stream_groups
from nanochat.training_routes.agent_curriculum import AgentCurriculum, read_curriculum
from nanochat.training_routes.agent_examples import bind_task
from nanochat.training_routes.encoding import encode_row
from nanochat.rollout import specification
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("family", sorted(EXTENDED))
def test_extended_views(family):
    options = dict(sample_count=3, task_family=family, template_version="zh-v3", counterfactual_rate=0)
    rows = list(generate(options))
    assert rows == list(generate(options))
    assert len({row["group_id"] for row in rows}) == 3
    for row in rows:
        meta, env = row["agent_metadata"], row["environment"]
        assert meta["task_id"] == row["parent_id"] and len(meta["task_sha256"]) == 64
        assert public_prompt(env, "x") == public_prompt(dict(env, goal={}, orders={}, inventory={}), "x")
        messages = reference(row)
        if row["split"] != "test":
            assert all(p["group_id"] == row["group_id"] for p in preferences(row, messages))
        else:
            assert evaluate([row], "replay")["passed"] == 1
            fake = evaluate([row], "scripted", script=[dict(tool="finish", answer=env["goal"]["answer"])])
            assert fake["passed"] == 0 and fake["metrics"]["false_success_rate"]["value"] == 1


def test_dev_only_and_formal_recipes():
    for name in ("formal_cycle", "joint_control", "training_cycle.example"):
        config = json.loads(Path("configs/training", name+".json").read_bytes())
        for stage in config["stages"]:
            assert all(arg == "--prefetch-groups=0" for arg in stage.get("args", [])
                       if arg.startswith("--prefetch-groups"))
    curriculum = AgentCurriculum(read_curriculum(Path("configs/training/agent_curriculum_dev.json"), 100, "rlvr"), {})
    for update in range(1, 101):
        curriculum.promote(update, lambda: {"validation": {"verified_accuracy": .7}})
    assert curriculum.state["level"] == 9


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_free_prefetch_exact(device):
    torch.manual_seed(413)
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len, cfg.compute_dtype = 2048, "float32"
    model = GPT(cfg).to(device).eval()
    model.init_weights()
    model.configure_attention_backend(torch.device(device), "sdpa")
    rows = list(generate(dict(sample_count=6, task_family="order", counterfactual_rate=0)))
    tasks, domains, declared, data = {}, {}, {}, []
    for row in rows[:4]:
        example = next(encode_row(row, "rlvr", tok, 2048))
        spec = specification(row, "mixed", row["answer"])
        data.append(bind_task(example, row, spec, tasks, domains, declared))
    args = SimpleNamespace(group_size=2, rollout_workers=1, reply_budget=10)
    def collect(example, rng):
        return sample_group(model, tok, example, rng, 2048, args, None, False, tasks, audit=True)

    def run(depth):
        rng = random.Random(42)
        results = list(stream_groups(data, collect, rng, depth, group_size=args.group_size))
        return results, rng.getstate(), torch.get_rng_state(), torch.cuda.get_rng_state() if device == "cuda" else None

    serial = run(0)
    for depth in (1, 2, 4):
        parallel = run(depth)
        assert serial[:2] == parallel[:2]
        torch.testing.assert_close(serial[2:], parallel[2:], rtol=0, atol=0)


def test_prefetch_close_commits_only_consumed_candidates():
    rng = random.Random(71)
    expected = random.Random(71)
    stream = stream_groups([0, 1, 2], lambda _, r: [r.randrange(2**31) for _ in range(4)],
                           rng, 3, group_size=4)
    assert next(stream) == [expected.randrange(2**31) for _ in range(4)]
    stream.close()
    assert rng.getstate() == expected.getstate()
    legacy = random.Random(71)
    result = list(stream_groups([0], lambda _, r: r.randrange(2**31), legacy, 1,
                                group_size=4, legacy_rng=True))
    assert result == [random.Random(random.Random(71).getrandbits(64)).randrange(2**31)]


def test_chat_sft_and_stage_supervise_identical_decisions():
    from nanochat.training_ops.recipe_sources import _agent, render_agent
    from data.agent_zh.views import demonstration
    tok = make_tokenizer()
    scene = next(generate(dict(sample_count=3, task_family="correct", counterfactual_rate=0)))
    row = demonstration(scene, reference(scene), "sft")
    cleaned = _agent(row, scene, "train", "sft")
    assert cleaned["agent_skip"] == [1]
    ids, mask, _, stats = render_agent(tok, cleaned)
    [(x, y)] = next(encode_row(row, "distill", tok, 4096))
    assert x == ids[:-1] and y == [v if m else -100 for v, m in zip(ids[1:], mask[1:])]
    assert stats["observation_tokens"] and stats["argument_tokens"]
    assert sum(mask) == stats["action_tokens"] + stats["answer_tokens"] < stats["assistant_tokens"]
