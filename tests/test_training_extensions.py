import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_checkpoint_manager import make_tokenizer, small_config

from nanochat.gpt import GPT
from nanochat.agent.trajectories import verified_episode
from nanochat.training_routes.parallel import checkpoint_weights, shard_ffns
from scripts.scaling_law import plan, summarize


@pytest.mark.parametrize("mode", ["tp", "ep"])
def test_shards(mode):
    config = replace(
        small_config(make_tokenizer()),
        n_layer=2,
        residual_span=2,
        ffn_activation="swiglu",
        experts=4 if mode == "ep" else 0,
        expert_top_k=2 if mode == "ep" else 1,
        compute_dtype="float32",
    )
    model = GPT(config)
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            for name, param in block.mlp.named_parameters():
                if "c_proj" in name:
                    param.normal_(0, 0.03)
    other = copy.deepcopy(model)
    shard_ffns(other, mode, ["cpu", "cpu", "cpu"])
    ids = torch.tensor([[1, 2, 3]])
    a, b = model(ids), other(ids)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    for m, out in [(model, a), (other, b)]:
        out.square().mean().backward()
        torch.optim.SGD(m.parameters(), lr=0.1).step()
    torch.testing.assert_close(model.state_dict(), checkpoint_weights(other), atol=1e-5, rtol=1e-4)
    model.load_state_dict(checkpoint_weights(other))


def test_episode():
    def run(replies):
        return verified_episode(
            "question",
            [dict(action="ask", observation="42")],
            lambda messages, i: replies[i],
            "exact",
            "42",
            {},
        )

    assert run(["wrong"]) is None
    assert run(["ask", "bad"]) is None
    assert [m["content"] for m in run(["ask", "42"])] == ["question", "ask", "42", "42"]


def test_experiments():
    configs = [json.loads(Path(f"configs/training/{name}.example.json").read_bytes()) for name in ("scaling", "ablation")]
    assert len(list(plan(configs[0]))) == 4
    compute = dict(configs[0], target_flops=[10**15])
    del compute["steps"]
    for _, flags in plan(compute):
        assert "--target-flops=1000000000000000" in flags
        assert not any(flag.startswith("--num-iterations") for flag in flags)
    jobs = dict(plan(dict(configs[1], seeds=[1,2]), True))
    rows = {k:dict(tokens=10,bpb=1 if k.startswith("baseline") else 2) for k in jobs}
    report = summarize(rows, True)
    assert len(report["paired_delta_bpb"]) == 2
    assert all(r["stdev"] == 0 for r in report["delta_bpb_stats"].values())
    assert list(dict(plan(configs[1], True)))[0] == "baseline"
    rows = {
        f"{p}-{t}": dict(params=p, tokens=t, bpb=3 * p**-0.3 * t**-0.1) for p in (10, 20) for t in (50, 100)
    }
    assert summarize(rows, False)["log_bpb_fit"]["log_params"] == pytest.approx(-0.3)
    configs[1]["variants"]["bad"] = {"num-iterations": 10}
    with pytest.raises(ValueError):
        list(plan(configs[1], True))


def test_ablation_cpu(tmp_path, monkeypatch):
    import subprocess
    import sys

    from test_base_signal_resume import _write_shard

    for k, v in dict(
        NANOCHAT_BASE_DIR=str(tmp_path),
        NANOCHAT_DTYPE="float32",
        TORCHDYNAMO_DISABLE="1",
        WANDB_MODE="disabled",
        OMP_NUM_THREADS="1",
    ).items():
        monkeypatch.setenv(k, v)
    data = tmp_path / "data"
    _write_shard(data / "train/tiny.parquet", offset=0)
    _write_shard(data / "val/tiny.parquet", offset=100)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.tok_train",
            f"--dataset-path={data}",
            "--vocab-size=280",
            "--max-chars=100",
        ],
        check=True,
    )
    base = {
        "dataset-path": str(data),
        "device-type": "cpu",
        "attention-backend": "sdpa",
        "depth": 2,
        "aspect-ratio": 64,
        "head-dim": 64,
        "attention": "mha",
        "window-pattern": "L",
        "max-seq-len": 64,
        "ffn-align": 64,
        "embedding-precision": "C",
        "device-batch-size": 1,
        "independent-documents": True,
        "total-batch-size": 64,
        "packing-buffer-size": 4,
        "eval-every": 1,
        "eval-tokens": 64,
        "core-metric-every": -1,
        "sample-every": -1,
        "num-iterations": 1,
    }
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(dict(base=base, variants={"skip": {"residual-span": 2}})))
    root = tmp_path / "results"
    subprocess.run(
        [sys.executable, "-m", "scripts.ablation", str(spec), "--output", str(root), "--execute"], check=True
    )
    result = json.loads((root / "summary.json").read_bytes())
    assert result["delta_bpb"]["baseline"] == 0
    assert result["trials"]["skip"]["tokens"] == 64
