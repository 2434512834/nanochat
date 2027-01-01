"""Exercise the actual torchrun entry point with two Gloo workers."""
import json
import os
import subprocess
import sys

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint, load_optimizer_checkpoint, build_model
from nanochat.checkpoint_resume import validate_optimizer_shard
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.stage_optimizer import STAGE_OPTIMIZER_LAYOUT
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("cross_rank", [False, True, "sharded"])
def test_parallel_cpt(tmp_path, cross_rank):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    if cross_rank:
        config.experts = 4
        config.expert_top_k = 2
    if cross_rank == "sharded":
        config.n_layer = 2
        config.smear = config.backout = config.residual_lambda = True
        config.first_dense_layers = 1
        config.expert_hidden_dim = 24
        config.expert_latent_dim = 16
        config.router_bias_rate = .01
        config.shared_expert = True
    model = GPT(config)
    model.init_weights()
    source = tmp_path / "source"
    output = tmp_path / "out"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('{"text":"abc"}\n{"text":"defgh"}\n', encoding="utf8")
    val.write_text(json.dumps({"text": "ijk"}), encoding="utf8")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc-per-node=2", "-m", "scripts.cpt_train", "--parallel", "data",
                    "--device", "cpu", "--steps", "2", "--train", str(train),
                    "--validation", str(val), "--source-dir", str(source), "--source-step", "0",
                    "--output-dir", str(output), *(["--expert-parallel", "--save-every=1"] if cross_rank == "sharded" else
                    ["--cross-rank-experts"] if cross_rank else []),
                    "--sampler", "length", "--data-guard", "dedup", "--lr-decay", "cosine"]
    if cross_rank == "sharded":
        (tmp_path/"past").write_text('{"text":"old"}')
        (tmp_path/"held").write_text('{"text":"holdout"}')
        cfg = tmp_path/"continual.json"
        cfg.write_text(json.dumps(dict(kd_weight=.4,domains=dict(past=dict(train="past",validation="held")))))
        command.extend(["--continual-config",str(cfg)])
    def run(cmd):
        subprocess.run(cmd, env={**os.environ, "OMP_NUM_THREADS": "1"}, check=True, timeout=200)
    run(command)
    cpu = torch.device("cpu")
    _, _, meta = build_model(output, 2, cpu, "eval")
    assert meta["optimizer_ranks"] == [0, 1]
    assert meta["stage_resume"]["contract"]["optimizer_state_layout"] == STAGE_OPTIMIZER_LAYOUT
    states = [load_optimizer_checkpoint(output, 2, cpu, rank=r) for r in range(2)]
    with pytest.raises(ValueError, match="shard layout or rank"):
        validate_optimizer_shard(meta, states[0], rank=1)
    for rank, state in enumerate(states):
        shard = state["stage_optimizer_shard"]
        assert (shard["rank"], shard["world_size"], shard["layout"]) == (rank, 2, STAGE_OPTIMIZER_LAYOUT)
        for group, mapping in zip(state["param_groups"], shard["param_groups"], strict=True):
            if group["kind"] == "muon" and not group.get("expert_local"):
                moment = state["state"][group["params"][0]]["momentum_buffer"]
                assert moment.shape[0] == (len(mapping["parameters"]) + 1) // 2
    assert states[0]["stage_rng"]["sampler"] != states[1]["stage_rng"]["sampler"]
    if cross_rank == "sharded":
        assert meta["continual"]["updates"] == 2
        trained, _, _ = build_model(output, 2, cpu, "eval")
        full = len(list(trained.parameters()))
        per_expert = len(list(trained.transformer.h[1].mlp.experts[0].parameters()))
        for state in states:
            groups = state["param_groups"]
            assert sum(len(group["params"]) for group in groups) == full - 2 * per_expert
            assert sum(len(group["params"]) for group in groups if group.get("expert_local")) == 2 * per_expert
        assert torch.isfinite(trained(torch.tensor([[1,2,3]]))).all()
        import shutil
        completed = output.rename(tmp_path / "completed")
        shutil.copytree(completed, output, ignore=shutil.ignore_patterns("*000002*"))
        run(command + ["--resume-step=1"])
        restored, _, _ = build_model(output, 2, cpu, "eval")
        torch.testing.assert_close(restored.state_dict(), trained.state_dict(), rtol=0, atol=0)
