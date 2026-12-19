"""Exercise the actual torchrun entry point with two Gloo workers."""
import json
import os
import subprocess
import sys

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint, load_optimizer_checkpoint, build_model
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("cross_rank", [False, True])
def test_parallel_cpt(tmp_path, cross_rank):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    if cross_rank:
        config.experts = 4
        config.expert_top_k = 2
    model = GPT(config)
    model.init_weights()
    source = tmp_path / "source"
    output = tmp_path / "out"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('{"text":"abc"}\n{"text":"defgh"}\n', encoding="utf8")
    val.write_text(json.dumps({"text": "ijk"}), encoding="utf8")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc-per-node=2", "-m", "scripts.cpt_train", "--parallel", "data",
                    "--device", "cpu", "--steps", "2", "--train", str(train),
                    "--validation", str(val), "--source-dir", str(source), "--source-step", "0",
                    "--output-dir", str(output), *(["--cross-rank-experts"] if cross_rank else ["--recompute", "block"]), "--loss-chunk-size", "2",
                    "--sampler", "length", "--data-guard", "dedup", "--lr-decay", "cosine"],
                   env={**os.environ, "OMP_NUM_THREADS": "1"}, check=True, timeout=120)
    cpu = torch.device("cpu")
    _, _, meta = build_model(output, 2, cpu, "eval")
    assert meta["optimizer_ranks"] == [0, 1]
    states = [load_optimizer_checkpoint(output, 2, cpu, rank=r) for r in range(2)]
    assert states[0]["stage_rng"]["sampler"] != states[1]["stage_rng"]["sampler"]
    torch.testing.assert_close(states[0]["state"], states[1]["state"], rtol=0, atol=0)
