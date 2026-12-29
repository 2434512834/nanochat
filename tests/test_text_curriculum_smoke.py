"""Offline wiring test with real updates. No production plan, selection or promotion."""
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, build_model
from scripts.stage_pipeline import run_pipeline
from scripts.training_cycle import execute, train_direct
from test_base_signal_resume import _write_shard, _run_training


@pytest.mark.skipif(os.environ.get("NANOCHAT_TEST_TEXT_CHAIN") != "1", reason="opt in to CPU text curriculum")
def test_from_raw_text_to_preferences(tmp_path, monkeypatch):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    for key, value in dict(NANOCHAT_BASE_DIR=str(tmp_path), NANOCHAT_DTYPE="float32",
                           TORCH_COMPILE_DISABLE="1", OMP_NUM_THREADS="1",
                           WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES="").items():
        monkeypatch.setenv(key, value)
    data = tmp_path / "text"
    chat = tmp_path / "dialogue"
    for split, offset in (("train", 0), ("val", 100)):
        _write_shard(data / split / "sample.parquet", offset=offset)
        (chat / split).mkdir(parents=True)
        # Each prompt differs. Learn a simple constant response so even a tiny
        # model can generate both successful and unsuccessful verified rollouts.
        prompts = [f"train count {i}" if split == "train" else f"v{i}" for i in range(80)]
        pq.write_table(pa.table({"turns": [[prompt, "2"] for prompt in prompts]}),
                       chat / split / "sample.parquet", row_group_size=10)
    execute("tok_train", [f"--dataset-path={data}", "--vocab-size=280", "--max-chars=100"])
    folders = {k: tmp_path / name / "tiny" for k, name in CHECKPOINT_FAMILIES.items()}
    common = ["--device-type=cpu", "--attention-backend=sdpa", "--device-batch-size=1",
              "--max-seq-len=64", "--total-batch-size=64"]
    plan = dict(mode="base", steps=2, args=[*common, "--eval-tokens=64", f"--dataset-path={data}",
        "--depth=1", "--aspect-ratio=64", "--head-dim=64", "--attention=mha", "--window-pattern=L",
        "--embedding-precision=C", "--weight-decay=0", "--packing-buffer-size=4",
        "--core-metric-every=-1", "--sample-every=-1", "--eval-every=1"])
    interrupted = _run_training([*plan["args"], "--num-iterations=2", "--model-tag=tiny"],
                                base_dir=tmp_path, send_signal=True)
    assert interrupted.returncode == 0, interrupted.stdout + interrupted.stderr
    assert (folders["base"] / "meta_000001.json").is_file()
    assert not (folders["base"] / "meta_000002.json").exists()
    train_direct(plan, folders["base"], None)

    def load(mode, step):
        model, _, meta = build_model(folders[mode], step, torch.device("cpu"), "eval")
        assert all(torch.isfinite(p).all() for p in model.parameters())
        return model, meta

    def native(mode, source, step, rows, *extra):
        args = ["--device=cpu", "--compute-dtype=float32", "--data-guard=reject", *extra]
        for split, row in zip(("train", "validation"), rows, strict=True):
            path = tmp_path / f"{mode}-{split}.jsonl"
            path.write_text(json.dumps(row) + "\n")
            args.append(f"--{split}={path}")
        manifest = tmp_path / f"{mode}.json"
        manifest.write_text(json.dumps(dict(version=1, profile="diagnostic",
            source=dict(dir=str(folders[source]), step=step),
            stages=[dict(mode=mode, name=mode, steps=1, output_dir=str(folders[mode]), args=args)])))
        run_pipeline(manifest)
        parent, origin = load(source, step)
        child, result = load(mode, 1)
        assert result["stage_training"]["source"]["checkpoint_id"] == origin["checkpoint_id"]
        assert any(not torch.equal(p, q) for p, q in zip(parent.parameters(), child.parameters(), strict=True))

    native("cpt", "base", 2, [dict(text="hello world"), dict(text="a different document")])
    # With the real B=64 Base correction (1/sqrt(8192)), the old 16-step
    # fixture has no successful rollout. Keep the strict RLVR variation gate.
    # Use an explicit smoke qualification policy for four packed validation rows.
    sft = dict(mode="sft", steps=256, args=[*common, "--eval-tokens=256",
        f"--sft-dataset-path={chat}", "--chatcore-every=-1",
        "--eval-every=128", "--save-every=128", "--mmlu-epochs=0", "--gsm8k-epochs=0",
        "--min-val-examples=1", "--min-val-targets=1", "--min-val-task-examples=1"])
    train_direct(sft, folders["sft"], dict(family="cpt", step=1))
    _, base = load("base", 2)
    a, cpt = load("cpt", 1)
    b, tuned = load("sft", sft["steps"])
    assert cpt["base_optimizer"]["checkpoint_id"] == base["checkpoint_id"]
    assert [g["initial_lr"] for g in tuned["sft_resume"]["optimizer_groups"]] == pytest.approx(
        base["optimizer_group_initial_lrs"])
    assert any(not torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))
    native("distill", "sft", sft["steps"], [dict(prompt=q, response="2", teacher="fixture")
                                  for q in ("say two", "echo two")])
    native("rlvr", "distill", 1, [dict(prompt=q, answer="2") for q in ("count 1+1", "count 4-2")],
           "--group-size=32", "--reply-budget=4")
    native("dpo", "rlvr", 1, [dict(prompt=q, chosen="2", rejected="0")
                               for q in ("what is 3-1", "what is 8/4")])
    final, meta = load("dpo", 1)
    assert len(list(final.generate([1, 2], max_tokens=2, temperature=0))) == 2
    from eval.promotion import evaluate_dev
    from eval.fixed_scoring import sha256_file
    suite = tmp_path / "unseen.jsonl"
    case = dict(id="fresh", domain="copy", slice="fixed", metric="exact", scoring_rule="literal_v2",
                family_id="new", origin="synthetic-audit",
                messages=[dict(role="user", content="return the digit two")], answer="2")
    suite.write_text(json.dumps(case) + "\n")
    gate = dict(suite=str(suite), sha256=sha256_file(suite), device="cpu", max_new_tokens=4)
    report = json.loads(evaluate_dev(gate, folders["dpo"], 1, meta["checkpoint_id"], tmp_path).read_bytes())
    assert report["scoring"]["normalized"]["overall"]["total"] == 1
    assert report["model"]["checkpoint_id"] == meta["checkpoint_id"]
