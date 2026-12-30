"""Distributed BASE acceptance through the actual training entry point."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import build_model, load_checkpoint_with_tokenizer, load_optimizer_checkpoint
from nanochat.distributed import runtime as parallel_runtime
from nanochat.distributed.resources import estimate_memory
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.parallel import partition_experts
from test_base_four_step_resume import _exact
from test_base_signal_resume import _events, _make_tokenizer, _write_shard


_PROBE = r"""
import json
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

from nanochat import checkpoint_manager
from nanochat.gpt import GPT

rank = int(os.environ["RANK"])
trace = Path(os.environ["NANOCHAT_MOE_TEST_TRACE"]) / f"rank{rank}.jsonl"
to_empty = GPT.to_empty
load = GPT.load_state_dict
forward = GPT.forward

def record(**fields):
    with trace.open("a") as stream:
        print(json.dumps(fields), file=stream)

def inventory(model):
    return {
        "expert_counts": [len(block.mlp.experts) for block in model.transformer.h if hasattr(block.mlp, "experts")],
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "meta": all(p.is_meta for p in model.parameters()),
    }

def observe_materialization(self, *args, **kwargs):
    before = inventory(self)
    start = perf_counter()
    value = to_empty(self, *args, **kwargs)
    record(event="to_empty", **before, seconds=perf_counter() - start,
           peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value

def observe_load(self, state_dict, *args, **kwargs):
    before = inventory(self)
    start = perf_counter()
    value = load(self, state_dict, *args, **kwargs)
    if self.config.experts and before["meta"] and kwargs.get("assign"):
        record(event="load", **before, seconds=perf_counter() - start,
               expert_keys=sorted(name for name in state_dict if ".mlp.experts." in name),
               peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value

def observe_tokens(self, tokens, targets=None, *args, **kwargs):
    if self.training and targets is not None:
        record(event="tokens", tokens=tokens.tolist(), targets=targets.tolist())
    return forward(self, tokens, targets, *args, **kwargs)

GPT.to_empty = observe_materialization
GPT.load_state_dict = observe_load
GPT.forward = observe_tokens
if os.environ.get("NANOCHAT_EXPECT_EP_REJECTION"):
    def unexpected_archive_load(*args, **kwargs):
        raise AssertionError("incompatible expert topology loaded model weights")

    checkpoint_manager._read_model_state = unexpected_archive_load
sys.argv[0] = "scripts.base_train"
runpy.run_module("scripts.base_train", run_name="__main__")
"""


def launch(root, trace, wrapper, args, *, stop=0, resume=False, reject=None):
    root.mkdir(exist_ok=True)
    trace.mkdir()
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1", OMP_NUM_THREADS="1",
               NANOCHAT_MOE_TEST_TRACE=str(trace), NANOCHAT_STRICT_REPLAY="1", TORCH_COMPILE_DISABLE="1",
               PYTHONPATH=os.pathsep.join(filter(None, (str(repo), os.environ.get("PYTHONPATH")))))
    env.pop("NANOCHAT_RUN_ID", None)
    env.pop("NANOCHAT_TRIAL_RESULT", None)
    env.pop("NANOCHAT_GRID_CHUNK", None)
    if stop:
        env.update(NANOCHAT_GRID_CHUNK=str(stop), NANOCHAT_TRIAL_RESULT=str(root / "trial.json"))
    if resume:
        args = [arg for arg in args if not arg.startswith("--tokenizer-dir=")] + ["--resume-from-step=2"]
    if reject is not None:
        env["NANOCHAT_EXPECT_EP_REJECTION"] = "1"
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
               str(wrapper), *args]
    with (trace / "train.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=150)
    if reject is not None:
        log = (trace / "train.log").read_text(encoding="utf-8")
        assert process.returncode != 0 and reject in log, log[-13000:]
        assert "incompatible expert topology loaded model weights" not in log
    else:
        assert process.returncode == 0, (trace / "train.log").read_text(encoding="utf-8")[-13000:]


def rows(trace, rank, event):
    data = (trace / f"rank{rank}.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for line in data if (row := json.loads(line))["event"] == event]


def update_outcomes(checkpoint):
    fields = ("step", "valid_targets", "loss_nats_sum", "loss_per_target", "learning_rates", "muon_momentum")
    return sorted(tuple(event[key] for key in fields) for path in checkpoint.rglob("events.jsonl")
                  for event in _events(path.parent) if event["event"] == "update")


@pytest.mark.parametrize("profile", ["native", "qwen4", "kimi-pro"])
def test_meta_shard_initialization_preserves_replicas_and_global_expert_seeds(profile):
    config = GPTConfig(n_layer=3, n_embd=64, n_head=2, n_kv_head=2, vocab_size=128, sequence_len=8,
                       experts=4, expert_top_k=2, expert_hidden_dim=32, expert_latent_dim=32,
                       shared_expert=True, first_dense_layers=1, shared_expert_hidden_dim=48,
                       text_profile=profile, router_bias_rate=.01, compute_dtype="float32")

    def initialize(rank=None):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            with torch.device("meta"):
                model = GPT(config)
            if rank is not None:
                partition_experts(model, None, SimpleNamespace(rank=rank, size=2))
            model.to_empty(device="cpu")
            model.init_weights(expert_seed=135)
            return model, torch.get_rng_state()

    full, full_rng = initialize()
    global_state = full.state_dict()
    for rank in range(2):
        shard, local_rng = initialize(rank)
        assert torch.equal(local_rng, full_rng)
        for block in shard.transformer.h[1:]:
            assert block.mlp.expert_start == rank * 2
            assert block.mlp.router.out_features == 4 and len(block.mlp.experts) == 2
        for key, value in shard.state_dict().items():
            if ".mlp.experts." in key:
                stem, name = key.split(".experts.", 1)
                ordinal, param = name.split(".", 1)
                key = f"{stem}.experts.{rank * 2 + int(ordinal)}.{param}"
            torch.testing.assert_close(value, global_state[key], atol=0, rtol=0)
    first, later = full.transformer.h[1].mlp, full.transformer.h[2].mlp
    assert not torch.equal(first.experts[0].c_fc.weight, first.experts[2].c_fc.weight)
    assert not torch.equal(first.experts[0].c_fc.weight, later.experts[0].c_fc.weight)


def test_partition_rejects_bad_nonlocal_weight_before_mutating_layout():
    with torch.device("meta"):
        model = GPT(GPTConfig(n_layer=2, n_embd=64, n_head=2, n_kv_head=2, vocab_size=128,
                              experts=4, expert_top_k=2))
    state = model.state_dict()
    key = "transformer.h.0.mlp.experts.3.c_fc.weight"
    state[key] = state[key][1:, :]
    with pytest.raises(ValueError, match="expert checkpoint shape"):
        partition_experts(model, state, SimpleNamespace(rank=0, size=2))
    assert not getattr(model, "expert_parallel", False)
    assert len(model.transformer.h[0].mlp.experts) == 4
    assert key in state


def test_ep_admission_budgets_local_experts_before_cuda_allocation(monkeypatch):
    with torch.device("meta"):
        model = GPT(GPTConfig(n_layer=2, n_embd=64, n_head=2, n_kv_head=2, vocab_size=128,
                              experts=8, expert_hidden_dim=192))
    config = SimpleNamespace(data_parallel=2, expert_parallel=2, reducer="native", activation_mib=0,
                             reserve_mib=0, check_model=lambda *_: None)
    full = estimate_memory(config, ((p.shape, 1, p.requires_grad) for p in model.parameters()),
                           sum(b.numel() * b.element_size() for b in model.buffers()))
    monkeypatch.setattr(parallel_runtime, "_agree", lambda *_: None)
    monkeypatch.setattr(parallel_runtime, "snapshot", lambda _: [{"free_bytes": sum(full.values()) - 1}])
    local = parallel_runtime.preflight(config, SimpleNamespace(), model, torch.float32, torch.device("cuda"))
    parameters = sum(p.numel() for p in model.parameters())
    experts = sum(p.numel() for key, p in model.named_parameters() if ".mlp.experts." in key)
    assert local["estimated_bytes"]["parameters"] == 4 * (parameters - experts // 2)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_base_ep_materializes_and_resumes_only_local_experts(tmp_path):
    data = tmp_path / "dataset"
    for split, offset in (("train", 0), ("val", 100)):
        _write_shard(data / split / "sample.parquet", offset=offset)
    tok = tmp_path / "tokenizer"
    _make_tokenizer(tok)
    wrapper = tmp_path / "base_ep_probe.py"
    wrapper.write_text(_PROBE, encoding="utf-8")
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--execution-mode=eager", "--attention=mha",
        "--depth=2", "--aspect-ratio=32", "--head-dim=32", "--window-pattern=L", "--max-seq-len=8",
        "--device-batch-size=1", "--total-batch-size=32", "--num-iterations=4",
        "--moe", "--experts=4", "--expert-top-k=2", "--shared-expert", "--expert-hidden-dim=32",
        "--shared-expert-hidden-dim=48", "--expert-latent-dim=32", "--first-dense-layers=1",
        "--router-bias-rate=.01", "--expert-parallel", "--max-grad-norm=1", "--weight-decay=0",
        "--warmup-steps=2", "--save-every=2", "--save-every-seconds=0", "--packing-buffer-size=4",
        "--model-tag=ep", "--core-metric-every=-1", "--sample-every=-1", "--eval-every=1",
        "--eval-final-only", "--eval-tokens=16", f"--dataset-path={data}", f"--tokenizer-dir={tok}",
    ]
    full, restarted = tmp_path / "full", tmp_path / "restarted"
    first, prefix, suffix = (tmp_path / name for name in ("continuous", "prefix", "suffix"))
    launch(full, first, wrapper, args)
    full_model = full / "base_checkpoints/ep"
    weights, _, left, _ = load_checkpoint_with_tokenizer(full_model, 4, "cpu")
    global_params = sum(value.numel() for name, value in weights.items() if not name.endswith(".route_bias"))
    expert_params = sum(value.numel() for name, value in weights.items() if ".mlp.experts." in name)
    expected_local_params = global_params - expert_params // 2
    for rank in range(2):
        entries = rows(first, rank, "to_empty")
        assert len(entries) == 1
        assert entries[0]["meta"] and entries[0]["expert_counts"] == [2]
        assert entries[0]["parameter_count"] == expected_local_params
    launch(restarted, prefix, wrapper, args, stop=2)
    other_topology = ["--cpu-data-parallel" if arg == "--expert-parallel" else arg for arg in args]
    launch(restarted, tmp_path / "wrong-topology", wrapper, other_topology, resume=True,
           reject="BASE checkpoint requires its original --expert-parallel mode for optimizer resume")
    launch(restarted, suffix, wrapper, args, resume=True)
    replay_model = restarted / "base_checkpoints/ep"
    replay_weights, _, right, _ = load_checkpoint_with_tokenizer(replay_model, 4, "cpu")
    _exact(weights, replay_weights)
    full_updates = update_outcomes(full_model)
    assert [update[0] for update in full_updates] == [1, 2, 3, 4]
    _exact(full_updates, update_outcomes(replay_model))
    for name in ("dataloader", "training_schedule", "val_bpb"):
        _exact(left[name], right[name])
    _exact(left["loop_state"]["torch_rng_states"], right["loop_state"]["torch_rng_states"])
    for rank in range(2):
        entries = rows(suffix, rank, "load")
        assert len(entries) == 1
        assert entries[0]["meta"] and entries[0]["expert_counts"] == [2]
        assert entries[0]["parameter_count"] == expected_local_params
        assert {key.split(".experts.")[-1].split(".")[0] for key in entries[0]["expert_keys"]} == {"0", "1"}
        _exact(load_optimizer_checkpoint(full_model, 4, "cpu", rank),
               load_optimizer_checkpoint(replay_model, 4, "cpu", rank))
        _exact(rows(first, rank, "tokens"), rows(prefix, rank, "tokens") + rows(suffix, rank, "tokens"))
        local, _, _ = build_model(full_model, 4, torch.device("cpu"), "train", attention_backend="sdpa",
                                  expert_group=SimpleNamespace(rank=rank, size=2))
        assert local.transformer.h[1].mlp.expert_start == rank * 2
        for key, value in local.state_dict().items():
            stem, separator, suffix_key = key.partition(".mlp.experts.")
            if separator:
                index, suffix_key = suffix_key.split(".", 1)
                key = f"{stem}{separator}{rank * 2 + int(index)}.{suffix_key}"
            _exact(value, weights[key])
