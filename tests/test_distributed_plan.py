"""Static distributed planning checks and local checkpoint recovery tests."""

import hashlib
import json
import math
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from nanochat.base_rng import capture_base_rng
from nanochat.distributed.collectives import (
    check_trace,
    gradient_reference,
    validate_exchanges,
    validate_order,
)
from nanochat.distributed.planning import build_plan
from nanochat.distributed.recovery import WINDOW, inspect_resume, windows
from nanochat.distributed.resources import adamw_sharded, estimate_memory
from nanochat.distributed.topology import ParallelConfig, parse_document
from scripts.distributed_plan import main, publish

CONFIGS = Path(__file__).resolve().parents[1] / "configs/training/distributed"


def config(name="dp"):
    return parse_document((CONFIGS / (name + ".json")).read_bytes())


@pytest.mark.parametrize("name", ["dp", "ddp", "fsdp2", "ep", "example"])
def test_matrix(name, tmp_path):
    source = CONFIGS / (name + ".json")
    argv = ["--dry-run", "--config", str(source), "--out", str(tmp_path)]
    imports = set(sys.modules)
    main(argv)
    assert not any(key.split(".")[0] == "torch" for key in set(sys.modules) - imports)
    path = tmp_path / "plan.json"
    raw = path.read_bytes()
    plan = json.loads(raw)
    assert plan["static_only"] and not plan["runtime_verified"]
    assert plan["source_sha256"][str(source.resolve())] == hashlib.sha256(source.read_bytes()).hexdigest()
    communication = plan["communication"]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(communication))
    main([*argv[:-1], str(tmp_path / "checked"), "--trace", str(trace)])
    assert json.loads((tmp_path / "checked/plan.json").read_text())["trace_checked"]
    with pytest.raises(SystemExit):
        main(argv)
    assert path.read_bytes() == raw
    ops = [event["operation"] for event in communication["events"]]
    names = [event["name"] for event in communication["events"]]
    assert "AllReduce" in ops and "AllGather" in ops
    if name == "ddp":
        assert "ReduceScatter" not in ops and "ddp_grad" in names and "muon_grad" not in names
    if name == "fsdp2":
        assert "owners_to_rows" in names and "block_grad" in names and "muon_grad" not in names
    if name == "ep":
        assert "expert_counts" in names and "AllToAll" in ops
        assert [r["experts"] for r in plan["ranks"]] == [[0, 2], [2, 4], [4, 6], [6, 8]]
    if name == "example":
        assert plan["runtime_guards"] and not plan["checkpoint"]["native_layout"]
        assert [s["layers"] for s in plan["stages"]] == [[0, 4], [4, 7]]
        assert [r["tokens"] for r in plan["ranks"][:4]] == [[0, 512], [512, 1024], [1024, 1536], [1536, 2048]]
        assert plan["batch"]["accumulation_steps"] == 8 and plan["world_size"] == 16
        assert [r["node"] for r in plan["ranks"]] == [i // 4 for i in range(16)]
        assert "SendRecv" in ops and "context_kv" in names and "forward_sequence" in names
        with pytest.raises(ValueError, match="TP/PP"):
            ParallelConfig(**config(name)["parallel"])
    else:
        assert plan["checkpoint"]["native_layout"] and not plan["runtime_guards"]


def test_original_parallel_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    c = config()
    c["training"]["strict_replay"] = True
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"parallel": c["parallel"]}))
    old = ParallelConfig.read(path)
    assert old.contract() == build_plan(c)["checkpoint"]["parallel"]
    assert old.local_size == old.data_parallel == 4
    with pytest.raises(ValueError):
        ParallelConfig.read(CONFIGS / "dp.json")
    for axis in ("tensor_parallel", "pipeline_parallel", "context_parallel", "sequence_parallel"):
        with pytest.raises(ValueError):
            ParallelConfig(data_parallel=4, **{axis: 2})
    with pytest.raises(ValueError):
        ParallelConfig(data_parallel=1)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("parallel", "data_parallel", True),
        ("parallel", "fsdp", 1),
        ("parallel", "activation_mib", -1),
        ("parallel", "nodes", 3),
        ("parallel", "distributed_checkpoint", False),
        ("parallel", "expert_parallel", 2),
        ("parallel", "sequence_parallel", 2),
        ("parallel", "reducer", "unknown"),
        ("parallel", "bucket_cap_mb", 12),
        ("parallel", "unknown", 0),
        ("parallel", "expert_parallel", 4),
        ("model", "compute_dtype", None),
        ("model", "n_embd", 42),
        ("model", "n_layer", False),
        ("model", "n_kv_head", 3),
        ("model", "unknown", 1),
        ("training", "gpus_per_node", 8),
        ("training", "total_batch_size", 127),
        ("training", "available_mib", 1),
        ("training", "device_batch_size", False),
        ("training", "strict_replay", 0),
    ],
)
def test_invalid_configuration(section, key, value):
    c = config()
    c[section][key] = value
    with pytest.raises(ValueError):
        build_plan(c)


@pytest.mark.parametrize(
    "name,patch",
    [
        ("ddp", {"parallel": {"fsdp": True}}),
        ("ddp", {"model": {"compute_dtype": "float16"}}),
        ("ddp", {"model": {"experts": 8}}),
        ("fsdp2", {"model": {"ffn_hidden_dim": 510}}),
        ("ep", {"model": {"experts": 6}}),
        ("example", {"model": {"n_layer": 1}}),
        ("example", {"model": {"sequence_len": 2046}}),
        ("example", {"model": {"n_kv_head": 1}}),
        ("example", {"model": {"ffn_hidden_dim": 1025}}),
    ],
)
def test_invalid_combinations(name, patch):
    c = config(name)
    for key, values in patch.items():
        c[key].update(values)
    with pytest.raises(ValueError):
        build_plan(c)


@pytest.mark.parametrize(
    "bad", [b"", b"{}", b'{"p":1,"p":2}', b'{"p":Infinity}', b'{"p":1e999}', b'{"p":"\\ud800"}', b'{"p":NaN}']
)
def test_cli_fails_closed(tmp_path, bad):
    source = tmp_path / "bad.json"
    source.write_bytes(bad)
    with pytest.raises(SystemExit):
        main(["--config", str(source), "--dry-run", "--out", str(tmp_path)])
    assert set(tmp_path.iterdir()) == {source}


def test_no_launch_or_overwrite(tmp_path):
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIGS / "dp.json"), "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="source changed"):
        publish(tmp_path / "plan.json", {}, {CONFIGS / "dp.json": "a" * 64})
    assert not list(tmp_path.iterdir())


def test_reference_gradient_and_sparse_dispatch():
    assert gradient_reference([0.0, 1.5, 1.0], [0, 1, 3]) == 0.625
    assert gradient_reference([3.3e38, 3.3e38], [1, 1]) == 3.3e38
    assert gradient_reference([65504.0, 65504.0], [1, 1]) == 65504.0
    for sums, counts in [
        ([], []),
        ([0], [0]),
        ([None], [1]),
        ([1], [0]),
        ([math.nan], [1]),
        ([math.inf], [1]),
        ([1], [True]),
        ([1], [1, 2]),
    ]:
        with pytest.raises(ValueError):
            gradient_reference(sums, counts)
    sent = [[3, 0], [3, 0]]
    validate_exchanges(sent, [[3, 3], [0, 0]], 3)
    for received in (sent, [[3, 2], [0, 0]], [[3, 3], [0, -1]], [[3, 3]]):
        with pytest.raises(ValueError):
            validate_exchanges(sent, received, 3)


def test_collective_divergence_and_cross_group_cycle():
    expected = build_plan(config("ep"))["communication"]
    for field, value in (
        ("operation", "AllGather"),
        ("dtype", "float16"),
        ("input_elements", True),
        ("reduction", "max"),
        ("repeat", 0),
    ):
        trace = deepcopy(expected)
        trace["events"][0][field] = value
        with pytest.raises(ValueError):
            check_trace(expected, trace)
    for seq in ([], [0, 0], [False], [999]):
        trace = deepcopy(expected)
        trace["order"][0] = seq
        with pytest.raises(ValueError):
            check_trace(expected, trace)
    groups = {"ab": [0, 1], "bc": [1, 2], "ca": [2, 0]}
    events = [{"group": group} for group in groups]
    validate_order(groups, events, [[0, 2], [0, 1], [1, 2]])
    with pytest.raises(ValueError, match="cycle"):
        validate_order(groups, events, [[2, 0], [0, 1], [1, 2]])


def test_adamw_threshold_and_empty_owners():
    assert not adamw_sharded((33, 31), 4)
    assert adamw_sharded((32, 32), 4)
    with pytest.raises(ValueError):
        adamw_sharded((1, 1024), 4)
    c = config()
    c["model"].update(n_layer=1, ffn_activation="relu2")
    stage = build_plan(c)["stages"][0]
    assert any(b["count"] == 1 and b["padding"] == 3 for b in stage["ownership"])
    assert any(b["matrix_owners"] == [[0, 1], [1, 1], [1, 1], [1, 1]] for b in stage["ownership"])
    c["training"]["gpus_per_node"] = c["parallel"]["data_parallel"] = 1
    assert build_plan(c)["communication"]["events"] == []


def test_cpu_reference_for_owner_padding_and_scatter():
    import torch

    c = config("fsdp2")
    c["model"].update(n_layer=3, n_embd=32, n_head=4, n_kv_head=2, vocab_size=66, sequence_len=16, ffn_hidden_dim=64)
    report = build_plan(c)
    world = report["world_size"]
    for bucket in report["stages"][0]["ownership"]:
        count = bucket["count"]
        rows, *cols = bucket["shape"]
        full = torch.arange(count * rows * math.prod(cols)).view(count, rows, *cols)
        if bucket["kind"] == "muon":
            shards = full.split(bucket["parameter_rows"], dim=1)
            assert len(shards) == world
            owned = [torch.cat([shard[lo:hi] for shard in shards], dim=1) for lo, hi in bucket["matrix_owners"]]
            assert torch.equal(torch.cat(owned), full)
            assert sum(bucket["slots_per_rank"] - len(part) for part in owned) == bucket["padding"]
        elif rows != bucket["optimizer_rows"]:
            shards = full.split(bucket["optimizer_rows"], dim=1)
            assert len(shards) == world and torch.equal(torch.cat(shards, dim=1), full)


def test_concurrent_publication(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "plan.json"

    def save(value):
        try:
            publish(path, {"value": value}, {})
        except FileExistsError:
            return None
        return value

    with ThreadPoolExecutor(max_workers=2) as threads:
        winners = [x for x in threads.map(save, [1, 2]) if x is not None]
    assert winners == [json.loads(path.read_text())["value"]]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "name,extra",
    [
        ("dp", {"n_layer": 1, "conditional_embedding": True}),
        ("dp", {"learned_rms_norm": True}),
        ("dp", {"learned_qk_norm": True}),
        ("dp", {"learned_rms_norm": True, "learned_qk_norm": False}),
        ("ddp", {"text_profile": "plain", "ffn_activation": "relu2"}),
        ("fsdp2", {"embedding_precision": "C"}),
        ("ep", {"shared_expert": True, "expert_hidden_dim": 96, "router_bias_rate": 0.1}),
    ],
)
def test_inventory_vs_cpu_model_and_preflight(name, extra):
    # CPU shape reference only. No model wrapping, backward, optimizer step or launcher.
    import torch

    from nanochat.gpt import GPT, GPTConfig

    c = config(name)
    c["model"].update(n_layer=3, n_embd=32, n_head=4, n_kv_head=2, vocab_size=66, sequence_len=16, ffn_hidden_dim=64)
    c["model"].update(extra)
    p = ParallelConfig(**c["parallel"])
    world = p.data_parallel
    plan = build_plan(c)
    with torch.random.fork_rng(devices=[]):
        model = GPT(GPTConfig(**c["model"]))
    shared, owned = [], []
    for key, parameter in model.named_parameters():
        if p.expert_parallel > 1 and ".mlp.experts." in key:
            ordinal = int(key.split(".experts.")[1].split(".")[0])
            if ordinal < model.config.experts // p.expert_parallel:
                owned.append(parameter)
        else:
            shared.append(parameter)
    shapes = [(tuple(x.shape), 1, x.requires_grad) for x in shared]
    private = [(tuple(x.shape), 1, x.requires_grad) for x in owned]
    elements = sum(x.numel() for x in shared + owned)
    trainable = sum(x.numel() for x in shared + owned if x.requires_grad)
    mats = Counter(shape for shape, _, grad in shapes if grad and len(shape) == 2)
    local_mats = Counter(shape for shape, _, grad in private if grad and len(shape) == 2)
    padded = sum(math.ceil(n / world) * world * a * b for (a, b), n in mats.items())
    polar = max(math.ceil(n / world) * (3 * a * b + 4 * min(a, b) ** 2) for (a, b), n in mats.items())
    local_polar = max((n * (3 * a * b + 4 * min(a, b) ** 2) for (a, b), n in local_mats.items()), default=0)
    private_elements = sum(x.numel() for x in owned if x.requires_grad and x.ndim == 2)
    buffers = sum(x.numel() * x.element_size() for x in model.buffers())
    expected = {
        "parameters": 4 * elements,
        "gradients": 4 * trainable,
        "moments": 8 * trainable,
        "buffers": buffers,
        "ddp_buckets": 4 * trainable if name == "ddp" else 0,
        "gather_and_scatter": 4 * (padded + 2 * padded // world + 2 * private_elements),
        "polar_workspace": 4 * max(polar, local_polar),
        "activations_and_workspace": p.activation_mib << 20,
        "reserve": p.reserve_mib << 20,
    }
    assert estimate_memory(p, shapes, buffers, private_shapes=private) == expected == plan["stages"][0]["estimated_bytes"]
    assert not torch.distributed.is_initialized()


# Recovery and checkpoint publication


CONFIG = Path(__file__).resolve().parents[1] / "configs/training/distributed/dp.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_meta(path, meta):
    raw = json.dumps(meta).encode()
    path.write_bytes(raw)
    return digest(raw)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux atomic archive publication")
def test_archive_refuses_a_destination_created_after_staging(tmp_path, monkeypatch):
    from nanochat.distributed import archive

    stage = tmp_path / "staged"
    stage.mkdir()
    payload = stage / "inventory.json"
    payload.write_bytes(b"staged archive")
    destination = tmp_path / "committed"
    original_sync = archive._sync_directory

    def create_destination(path):
        original_sync(path)
        if path == stage:
            destination.mkdir()

    monkeypatch.setattr(archive, "_sync_directory", create_destination)
    with pytest.raises(FileExistsError):
        archive._publish(stage, destination)

    assert destination.is_dir() and not list(destination.iterdir())
    assert payload.read_bytes() == b"staged archive"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux atomic archive publication")
def test_dcp_interrupted_before_commit_can_retry_same_destination(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.distributed import archive
    from test_checkpoint_manager import base_resume_metadata, checkpoint_weights_fixture, make_tokenizer, optimizer_fixture, small_config

    source = tmp_path / "native"
    packed = tmp_path / "archive"
    restored = tmp_path / "restored"
    tokenizer = make_tokenizer()
    metadata = {**base_resume_metadata(), "model_config": asdict(small_config(tokenizer)),
                "training_policy": {"target_weighting": "global_valid_token"}}
    save_checkpoint(source, 1, checkpoint_weights_fixture(tokenizer), optimizer_fixture(), metadata, tokenizer=tokenizer)
    port = (tmp_path / "gloo-store").as_uri()
    dist.init_process_group("gloo", init_method=port, rank=0, world_size=1, timeout=timedelta(seconds=30))
    try:
        def aborted_publish(stage, destination):
            assert stage.joinpath("inventory.json").is_file() and destination == packed
            raise OSError("simulated interruption before archive commit")

        with monkeypatch.context() as aborted:
            aborted.setattr(archive, "_publish", aborted_publish)
            with pytest.raises(RuntimeError, match="simulated interruption before archive commit"):
                archive.transfer(source, packed, step=1)

        orphan, = tmp_path.glob(".archive-partial-*")
        assert not packed.exists() and orphan.joinpath("inventory.json").is_file()
        receipt = archive.transfer(source, packed, step=1)
        archive.transfer(packed, restored, inventory_sha256=receipt["inventory_sha256"])
    finally:
        dist.destroy_process_group()

    expected = {p.relative_to(source): p.read_bytes() for p in source.rglob("*")
                if p.is_file() and p.suffix in {".pt", ".json"}}
    actual = {p.relative_to(restored): p.read_bytes() for p in restored.rglob("*") if p.is_file()}
    assert actual == expected


@pytest.fixture
def boundary(tmp_path):
    plan = build_plan(json.loads(CONFIG.read_text()))
    ranks = plan["checkpoint"]["optimizer_ranks"]
    files = []
    for name in ["model_000003.pt", *(f"optim_000003_rank{r}.pt" for r in ranks)]:
        # Deliberately not serialized tensors. Only the inventory may pass.
        raw = name.encode()
        (tmp_path / name).write_bytes(raw)
        files.append({"path": name, "size": len(raw), "sha256": digest(raw)})
    tokenizer = b'{"fixture":1}'
    (tmp_path / "tokenizers").mkdir()
    (tmp_path / "tokenizers" / (digest(tokenizer) + ".json")).write_bytes(tokenizer)
    states = [
        {
            "version": 2,
            "config": {
                "rank": rank,
                "world_size": 4,
                "split": "train",
                "batch_size": 2,
                "sequence_length": 2048,
                "dataset_signature": "e" * 64,
                "shuffle_seed": 7,
            },
            "cursor": {"group_pos": rank, "row_pos": 0, "epoch": 1},
            "buffer": [],
            "buffer_offsets": [],
        }
        for rank in ranks
    ]
    meta = {
        **plan["model"],
        "checkpoint_format_version": 2,
        "step": 3,
        "checkpoint_id": "a" * 32,
        "parallel": plan["checkpoint"]["parallel"],
        "optimizer_ranks": ranks,
        "device_batch_size": 2,
        "user_config": {},
        "training_schedule": {
            "total_batch_size": 65536,
            "num_iterations": 8,
            "grad_accum_steps": 4,
            "lr_update_endpoint": True,
            "data_shuffle_seed": 7,
        },
        "training_policy": {"target_weighting": "global_valid_token"},
        "precision_policy": {"compute_dtype": "bfloat16", "device": "cpu"},
        "loop_state": {"rng_version": 2, "torch_rng_states": [capture_base_rng("cpu", rank) for rank in ranks]},
        "dataloader": {"states": states},
        "tokenizer": {"sha256": digest(tokenizer)},
        "checkpoint_manifest": {"version": 2, "files": files},
    }
    # Keep persisted input independent from the in-memory expected contract.
    return plan, tmp_path / "meta_000003.json", json.loads(json.dumps(meta))


def test_resume_cli_and_integrity(boundary):
    plan, path, meta = boundary
    sha = write_meta(path, meta)
    out = path.parent / "checked"
    main(
        ["--config", str(CONFIG), "--dry-run", "--out", str(out), "--resume-meta", str(path), "--resume-sha256", sha]
    )
    result = json.loads((out / "plan.json").read_bytes())["resume"]
    assert not result["exact_replay_verified"] and not result["tensor_state_verified"]
    assert result["dcp_windows"] == 7
    assert result["inventory"]["training_world"] == 4
    with pytest.raises(ValueError, match="metadata SHA"):
        inspect_resume(plan, path, "0" * 64)
    shard = path.parent / "optim_000003_rank3.pt"
    shard.write_bytes(b"x" * shard.stat().st_size)
    with pytest.raises(ValueError, match="SHA"):
        inspect_resume(plan, path, sha)
    shard.unlink()
    with pytest.raises(FileNotFoundError):
        inspect_resume(plan, path, sha)
    shard.symlink_to(path)
    with pytest.raises(OSError):
        inspect_resume(plan, path, sha)


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m.update(step=4),
        lambda m: m.update(checkpoint_kind="diagnostic"),
        lambda m: m.update(checkpoint_id="changed"),
        lambda m: m.update(model_config_sha256="f" * 64),
        lambda m: m["model_config"].update(n_layer=10),
        lambda m: m["parallel"].update(data_parallel=8),
        lambda m: m["parallel"].update(fsdp=0),
        lambda m: m["optimizer_ranks"].pop(),
        lambda m: m["checkpoint_manifest"]["files"].pop(),
        lambda m: m["checkpoint_manifest"]["files"][1].update(path="../other"),
        lambda m: m["checkpoint_manifest"]["files"][1].update(path="model_000003.pt"),
        lambda m: m["checkpoint_manifest"]["files"][1].update(size=True),
        lambda m: m["loop_state"]["torch_rng_states"].pop(),
        lambda m: m["loop_state"]["torch_rng_states"][2].update(rank=1),
        lambda m: m["loop_state"]["torch_rng_states"][2].update(cpu=[]),
        lambda m: m["dataloader"]["states"][1]["config"].update(dataset_signature="d" * 64),
        lambda m: m["dataloader"]["states"][1]["cursor"].update(group_pos=2),
        lambda m: m["dataloader"]["states"][1].update(buffer=[3]),
        lambda m: m["training_schedule"].update(grad_accum_steps=2),
        lambda m: m["training_schedule"].update(matrix_optimizer="adamw"),
        lambda m: m.update(amp_scaler={"scale": 1}),
        lambda m: m["training_policy"].update(target_weighting="rank"),
        lambda m: m["tokenizer"].update(sha256="../"),
    ],
)
def test_reject_resume_drift(boundary, damage):
    plan, path, meta = boundary
    damage(meta)
    with pytest.raises(ValueError):
        inspect_resume(plan, path, write_meta(path, meta))


def test_reject_removed_precision(boundary):
    _, path, meta = boundary
    config = json.loads(CONFIG.read_bytes())
    config["model"]["compute_dtype"] = "float16"
    with pytest.raises(ValueError):
        build_plan(config)


def test_partition_windows_cover_each_byte():
    files = {"model_000003.pt": {"size": WINDOW + 1}, "meta_000003.json": {"size": WINDOW}}
    assert list(windows(files)) == [
        ("part-00000000", "meta_000003.json", 0, WINDOW),
        ("part-00000001", "model_000003.pt", 0, WINDOW),
        ("part-00000002", "model_000003.pt", WINDOW, 1),
    ]
    with pytest.raises(ValueError):
        list(windows({"../escape": {"size": 1}}))


def test_archive_bytes_checked_before_any_loader(boundary):

    from nanochat.distributed.archive import FORMAT, _read_archive, _try_io

    plan, path, meta = boundary
    native = inspect_resume(plan, path, write_meta(path, meta))["inventory"]
    root = path.parent / "archive"
    root.mkdir()
    parts = {}
    for name, *_ in windows(native["files"]):
        part = root / name
        part.mkdir()
        parts[name] = {}
        for item in (".metadata", "__0_0.distcp"):
            raw = (name + item).encode()
            (part / item).write_bytes(raw)
            parts[name][item] = {"size": len(raw), "sha256": digest(raw)}
    document = {"format": FORMAT, "torch": str(torch.__version__), "native": native, "parts": parts}
    inventory = root / "inventory.json"
    sha = write_meta(inventory, document)
    assert _read_archive(root, sha) == native
    assert _try_io(lambda: _read_archive(root, sha)) == [native, None]
    with pytest.raises(ValueError, match="SHA-256"):
        _read_archive(root, "0" * 64)
    (part / ".metadata").write_bytes(b"other")
    result, error = _try_io(lambda: _read_archive(root, sha))
    assert result is None and "partition SHA-256 mismatch" in error
    (root / "extra").mkdir()
    with pytest.raises(ValueError, match="partition index"):
        _read_archive(root, sha)
    assert not torch.distributed.is_initialized()
