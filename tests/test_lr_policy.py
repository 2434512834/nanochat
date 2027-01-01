"""Learning-rate control and exact, reusable finite-epoch admission budgets."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint_with_tokenizer
from nanochat.gpt import GPT, GPTConfig
from tokenizer_test_helpers import make_tokenizer
from nanochat.training_config import base_batch_lr_scale
from scripts.chat_sft_core import ConversationPacker
from nanochat.training_routes.lr_schedule import get_lr_multiplier
from scripts.sft_admission import combine_admission_plans, prepare_examples
from nanochat.reasoning.protocol import REGION_IDS


def _model(tokenizer=None, *, smear=False):
    config = GPTConfig(sequence_len=32, vocab_size=tokenizer.get_vocab_size() if tokenizer else 32,
                       n_layer=1, n_head=1, n_kv_head=1, n_embd=32,
                       ffn_hidden_dim=64, embedding_precision="C", compute_dtype="float32", smear=smear)
    model = GPT(config)
    model.init_weights()
    return model


@pytest.mark.parametrize("batch_size", [524288, 512, 8])
def test_smear_peak_respects_scalar_lr_and_batch_scaling(batch_size):
    model = _model(smear=True)
    optimizer = model.setup_optimizer(scalar_lr=0.5 * base_batch_lr_scale(batch_size))
    group = next(group for group in optimizer.param_groups
                 if any(param is model.smear_lambda for param in group["params"]))
    assert group["lr"] == pytest.approx(0.2 * base_batch_lr_scale(batch_size))


def test_zero_learning_rates_freeze_every_parameter(monkeypatch):
    import nanochat.optim as optim_module
    for name in ("adamw_step_fused", "muon_step_fused"):
        monkeypatch.setattr(optim_module, name, getattr(optim_module, name)._torchdynamo_orig_callable)
    model = _model()
    optimizer = model.setup_optimizer(embedding_lr=0, unembedding_lr=0, matrix_lr=0, scalar_lr=0)
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    optimizer.step()
    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]), name


def test_legacy_optimizer_restore_retains_its_committed_peak():
    model = _model()
    original = model.setup_optimizer(scalar_lr=0.5)
    current = model.setup_optimizer(scalar_lr=0.5 * base_batch_lr_scale(512))
    current.load_state_dict(original.state_dict())
    assert [group["initial_lr"] for group in current.param_groups] == [
        group["initial_lr"] for group in original.param_groups
    ]


def _packer(dataset, render, *, rank=0, world_size=1):
    return ConversationPacker(dataset, render, 0, row_capacity=8, batch_size=1,
                              buffer_size=2, rank=rank, world_size=world_size)


@pytest.mark.parametrize("layout", ["clean", "tail", "interleaved"])
def test_finite_admission_budget_is_independent_of_rejection_order(tmp_path, layout):
    good = [f"good-{index}" for index in range(4)]
    dataset = (good if layout == "clean" else good + [None] * 130 if layout == "tail"
               else [item for value in good for item in (None, value, None)] + [None] * 122)
    rendered = []
    def render(item):
        rendered.append(item)
        return [0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 0, 1, 1, 1, 1], 0
    packer = _packer(dataset, render)
    store = prepare_examples(packer, tmp_path, {"data": layout})
    try:
        assert rendered == good
        assert not packer.read_counts and packer.emitted == 0
        assert store.plan["accepted_examples"] == 4
        packer.prepared_examples = store
        committed = 0
        multipliers = []
        for step, batch in enumerate(packer):
            multipliers.append(get_lr_multiplier(step, 4, 0, .5, 0.))
            committed += len(batch.item_ids)
        assert multipliers == [1., 1., 1., .5]
        assert committed == 4
        assert rendered == good  # training consumed cached IDs; no second tokenization
        assert packer.emitted + sum(packer.rejected.values()) == len(dataset)
    finally:
        store.close()


@pytest.mark.parametrize("bind_admission_plan", [True, False])
def test_admission_reuse_and_packer_resume_do_not_render_again(tmp_path, bind_admission_plan):
    data = ["a", None, "b", "c", "d"]
    render = lambda _: ([0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 0, 1, 1, 1, 1], 0)
    packer = _packer(data, render)
    store = prepare_examples(packer, tmp_path, {"data": "frozen"})
    packer.prepared_examples = store
    packer.bind_admission_plan = bind_admission_plan
    first = next(packer)
    state = packer.state_dict()
    expected = [batch.item_ids for batch in packer]
    store.close()
    def fail(_):
        pytest.fail("cached admission rendered a second time")
    restored = _packer(data, fail)
    reused = prepare_examples(restored, tmp_path, {"data": "frozen"})
    try:
        assert reused.reused
        restored.prepared_examples = reused
        restored.bind_admission_plan = bind_admission_plan
        restored.load_state_dict(state)
        assert [batch.item_ids for batch in restored] == expected
        assert first.item_ids == (0,)
        if not bind_admission_plan:
            uncached = _packer(data, render)
            uncached.load_state_dict(state)
            assert [batch.item_ids for batch in uncached] == expected
    finally:
        reused.close()


def test_admission_budget_combines_disjoint_rank_partitions(tmp_path):
    data = [None, "a", "b", None, "c"]
    stores = []
    try:
        for rank in range(3):
            packer = _packer(data, lambda _: ([0, 1], [0, 1]), rank=rank, world_size=3)
            stores.append(prepare_examples(packer, tmp_path, {"data": "same"}))
        plan = combine_admission_plans([
            {"plan": store.plan, "fingerprint": store.fingerprint} for store in stores
        ], len(data))
        assert plan["accepted_examples"] == 3
        assert len(plan["rank_fingerprints"]) == 3
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize("buffer_size,batch_size", [(1, 2), (3, 2), (7, 4)])
def test_finite_horizon_matches_materialized_packing_across_ranks(tmp_path, monkeypatch, buffer_size, batch_size):
    # Mixed fits, tied lengths, a partial final batch, and one fully rejected rank.
    lengths = [8, None, 4, 4, 3, None, 7, 5, 2, None, 8, 2, 4, None, 2, 4, None, None]

    def render(length):
        return [0, *range(1, length)], [0, *([1] * (length - 1))]

    for rank in range(4):
        packer = ConversationPacker(lengths, render, 0, row_capacity=8, batch_size=batch_size,
                                    buffer_size=buffer_size, rank=rank, world_size=4)
        store = prepare_examples(packer, tmp_path, {"data": "packing-preview"})
        try:
            packer.prepared_examples = store
            with monkeypatch.context() as context:
                def unexpected_read(_index):
                    pytest.fail("Packing horizon should use verified lengths without a second SQLite scan")

                context.setattr(store, "get", unexpected_read)
                expected_batches = packer.finite_batch_count()
            assert not packer.read_counts and not packer.emitted_batches
            batches = list(packer)
            assert len(batches) == expected_batches
            assert all(sum(batch.item_target_counts) > 0 for batch in batches)
        finally:
            store.close()


def test_admission_rejects_mutated_cache_and_cleans_failed_stage(tmp_path):
    packer = _packer(["a"], lambda _: ([0, 1], [0, 1]))
    store = prepare_examples(packer, tmp_path, {"data": "same"})
    path = store.path
    store.close()
    connection = sqlite3.connect(path)
    connection.execute("DELETE FROM examples")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="bytes differ"):
        prepare_examples(packer, tmp_path, {"data": "same"})
    def fail(_):
        raise RuntimeError("injected admission error")
    broken = _packer(["a"], fail)
    with pytest.raises(RuntimeError, match="injected"):
        prepare_examples(broken, tmp_path, {"data": "broken"})
    assert len(list(tmp_path.glob("*/examples.sqlite"))) == 1
    assert not [path for path in tmp_path.iterdir() if path.is_dir() and path.name.startswith(".")]
    malformed = _packer(["a"], lambda _: ([0, -1], [0, 1]))
    rejected = prepare_examples(malformed, tmp_path, {"data": "malformed"})
    try:
        assert rejected.plan["rejected_reasons"] == {"invalid_tokens": 1}
        assert rejected.get(0) == (None, "invalid_tokens")
    finally:
        rejected.close()


def test_admission_recomputes_logical_fingerprint_even_if_file_checksum_is_updated(tmp_path):
    packer = _packer(["a"], lambda _: ([0, 1], [0, 1]))
    store = prepare_examples(packer, tmp_path, {"data": "same"})
    path, directory = store.path, store.directory
    store.close()
    connection = sqlite3.connect(path)
    connection.execute("UPDATE examples SET payload=? WHERE logical_id=0",
                       (json.dumps([[[0, 2], [0, 1], [REGION_IDS["ignore"], REGION_IDS["general"]], 0], None]),))
    connection.commit()
    connection.close()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="content differs"):
        prepare_examples(packer, tmp_path, {"data": "same"})


def test_admission_never_reads_wal_rows_outside_verified_main_database(tmp_path):
    packer = _packer(["a"], lambda _: ([0, 1], [0, 1]))
    initial = prepare_examples(packer, tmp_path, {"data": "same"})
    path, directory = initial.path, initial.directory
    initial.close()
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.close()  # Leave a WAL-mode header but no sidecars at reader startup.
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    reopened = prepare_examples(packer, tmp_path, {"data": "same"})
    writer = sqlite3.connect(path)
    try:
        before = path.stat()
        writer.execute("UPDATE examples SET payload=? WHERE logical_id=0",
                       (json.dumps([[[0, 2], [0, 1], [REGION_IDS["ignore"], REGION_IDS["general"]], 0], None]),))
        writer.commit()
        after = path.stat()
        assert (before.st_ino, before.st_size, before.st_mtime_ns) == (
            after.st_ino, after.st_size, after.st_mtime_ns,
        )
        with pytest.raises(ValueError, match="sidecar"):
            reopened.get(0)
        with pytest.raises(ValueError, match="sidecar"):
            reopened.packing_lengths()
    finally:
        if reopened is not None:
            reopened.close()
        writer.close()


def _tokenizer():
    return make_tokenizer(merges=False)


def test_real_finite_sft_uses_fixed_admitted_budget_and_resumes_exactly(tmp_path):
    from test_sft_trajectory import _run, _assert_identical

    tokenizer = _tokenizer()
    torch.manual_seed(142)
    model = _model(tokenizer)
    reference_root, resumed_root = tmp_path / "continuous", tmp_path / "resumed"
    source = reference_root / "base_checkpoints" / "trajectory"
    save_checkpoint(source, 0, model.state_dict(), None, {
        "model_config": asdict(model.config), "base_lr_scale": 0.03125, "training_schedule": {"total_batch_size": 512},
        "optimizer_lr_policy": {"version": 2, "smear_scalar_lr_ratio": .4},
    }, tokenizer=tokenizer)
    shutil.copytree(source, resumed_root / "base_checkpoints" / "trajectory")
    dataset = tmp_path / "data"
    for split in ("train", "val"):
        folder = dataset / split
        folder.mkdir(parents=True)
        question = "question-long" if split == "train" else "held-out test!"
        rows = [{"text": f"row {index}", "turns": [question, f"answer {index}"]}
                for index in range(4)]
        if split == "train":
            rows += [{"text": f"bad {index}", "turns": ["q", ""]} for index in range(6)]
        pq.write_table(pa.Table.from_pylist(rows), folder / "tiny.parquet")
    args = ["--device-type=cpu", "--attention-backend=sdpa", "--model-tag=trajectory",
            "--model-step=0", f"--sft-dataset-path={dataset}", "--max-seq-len=32",
            "--device-batch-size=1", "--total-batch-size=32", "--num-iterations=-1",
            "--eval-every=-1", "--eval-tokens=32", "--chatcore-every=-1", "--save-every=1",
            "--load-optimizer=0", "--min-val-examples=1", "--min-val-targets=1",
            "--min-val-task-examples=1"]
    result = _run(args, reference_root)
    assert result.returncode == 0, result.stdout + result.stderr
    failed = _run(args, resumed_root, crash=True)
    assert failed.returncode == 75, failed.stdout + failed.stderr
    continued = _run([*[arg for arg in args if not arg.startswith("--model-step=")],
                      "--resume-step=1"], resumed_root)
    assert continued.returncode == 0, continued.stdout + continued.stderr
    assert "local cache reused" in continued.stdout
    checkpoint = Path("chatsft_checkpoints") / "trajectory"
    multipliers = []
    for step in range(1, 5):
        weights, optimizer, metadata, _ = load_checkpoint_with_tokenizer(
            reference_root / checkpoint, step, torch.device("cpu"), load_optimizer=True,
        )
        peer_weights, peer_optimizer, peer_meta, _ = load_checkpoint_with_tokenizer(
            resumed_root / checkpoint, step, torch.device("cpu"), load_optimizer=True,
        )
        _assert_identical(weights, peer_weights)
        _assert_identical(optimizer, peer_optimizer)
        assert metadata["sft_resume"]["admission_plan"] == peer_meta["sft_resume"]["admission_plan"]
        assert metadata["sft_resume"]["config"]["data_budget_policy"] == "admitted-examples-v2"
        assert metadata["sft_resume"]["lr_total_steps"] == 4
        assert metadata["sft_resume"]["admission_plan"]["accepted_examples"] == 4
        multipliers.append(optimizer["param_groups"][0]["lr"] / optimizer["param_groups"][0]["initial_lr"])
    assert multipliers == [1., 1., 1., 0.]

    # A checkpoint without the current data budget must be rejected.
    # Reconstruct one from the same committed step without rewriting its
    # model/optimizer bytes; only the newer planning annotations are absent.
    legacy_root = tmp_path / "legacy"
    shutil.copytree(reference_root / "base_checkpoints", legacy_root / "base_checkpoints")
    legacy_checkpoint = legacy_root / checkpoint
    legacy_checkpoint.mkdir(parents=True)
    for path in (reference_root / checkpoint).glob("*000001*"):
        if path.is_file():
            shutil.copy2(path, legacy_checkpoint / path.name)
    shutil.copytree(reference_root / checkpoint / "tokenizers", legacy_checkpoint / "tokenizers")
    legacy_metadata_path = legacy_checkpoint / "meta_000001.json"
    legacy_metadata = json.loads(legacy_metadata_path.read_text())
    legacy_metadata["sft_resume"]["config"].pop("data_budget_policy")
    legacy_metadata["sft_resume"].pop("admission_plan")
    for state in legacy_metadata["sft_resume"]["rank_states"]:
        state["packer"].pop("admission_fingerprint")
    legacy_metadata_path.write_text(json.dumps(legacy_metadata))
    legacy = _run([*[arg for arg in args if not arg.startswith("--model-step=")],
                   "--resume-step=1"], legacy_root)
    assert legacy.returncode != 0
    assert "Unsupported SFT data budget policy" in legacy.stdout + legacy.stderr
    assert not (legacy_checkpoint / "meta_000002.json").exists()
