"""Process-level offline SFT recipe test using tiny synthetic task shards."""

import hashlib
import json
import os
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.gpt import GPT
from nanochat.mix_calibration import calibrate_mixture, normalized_content_hash, sampling_recipe
from nanochat.model_config import bind_model_config
from test_checkpoint_manager import make_tokenizer, small_config
from test_sft_trajectory import _assert_identical, _run


def _task(root, repo, subset, split, rows):
    directory = root / "task_data" / repo.replace("/", "--") / subset / split
    directory.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), directory / "tiny.parquet")
    manifest = dict(cache_version=1, repo_id=repo, subset=subset, split=split, files=["tiny.parquet"])
    (directory / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.skipif(os.environ.get("NANOCHAT_RUN_SFT_TRAJECTORY") != "1",
                    reason="opt-in CPU processes with NANOCHAT_RUN_SFT_TRAJECTORY=1")
def test_capped_recipe_survives_process_restart(tmp_path):
    root = tmp_path / "measurement"
    tokenizer = make_tokenizer()
    cfg = small_config(tokenizer)
    cfg.sequence_len = 128
    cfg.compute_dtype = "float32"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(142)
        model = GPT(cfg)
        model.init_weights()
    save_checkpoint(root / "base_checkpoints/trajectory", 0, model.state_dict(), None,
                    {**bind_model_config(cfg), "base_lr_scale": 0.015625, "training_schedule": {"total_batch_size": 128}},
                    tokenizer=tokenizer)
    # SmolTalk's fixed seed gives training rows x,x,x,y and dev d.
    chats = [dict(messages=[dict(role="user", content=tag + "?"),
                            dict(role="assistant", content=tag * 48)]) for tag in "dyxxx"]
    _task(root, "HuggingFaceTB/smol-smoltalk", "default", "train", chats)
    _task(root, "openai/gsm8k", "main", "train",
          [dict(question=q, answer="#### 1") for q in ("one?", "two?")])
    _task(root, "cais/mmlu", "all", "validation",
          [dict(subject="anatomy", question="third?", choices=list("abcd"), answer=2)])
    _task(root, "HuggingFaceTB/smol-smoltalk", "default", "test",
          [dict(messages=[dict(role="user", content="Test user"),
                          dict(role="assistant", content="Test assistant")])])
    _task(root, "openai/gsm8k", "main", "test",
          [dict(question="Test math?", answer="#### 2")])
    _task(root, "cais/mmlu", "all", "test",
          [dict(subject="anatomy", question="Test knowledge?", choices=list("abcd"), answer=3)])
    full, part = tmp_path / "continuous", tmp_path / "interrupted"
    for destination in (full, part):
        shutil.copytree(root, destination)
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--model-tag=trajectory",
        "--max-seq-len=128", "--device-batch-size=1", "--total-batch-size=128",
        "--num-iterations=2", "--eval-every=-1", "--eval-tokens=512", "--timing-warmup-steps=0",
        "--chatcore-every=-1", "--save-every=1", "--load-optimizer=0",
        "--min-val-examples=1", "--min-val-targets=1", "--min-val-task-examples=1",
        "--sft-shuffle-seed=23", "--mmlu-epochs=0", "--gsm8k-epochs=0",
    ]

    def run(folder, *, resume=False, crash=False):
        cache_args = ["--tokenized-cache-dir", str(tmp_path / "sft_tokens")] if folder == part else []
        result = _run([*args, *cache_args, "--resume-step=1" if resume else "--model-step=0"], folder, crash=crash)
        assert result.returncode == (75 if crash else 0), result.stdout[-1400:] + result.stderr[-1600:]
        if resume:
            assert "local cache reused" in result.stdout

    directory = "chatsft_checkpoints/trajectory"
    run(root)
    meta = json.loads((root / directory / "meta_000002.json").read_bytes())
    assert sorted(c["exposures"] for c in meta["sft_content_exposures"]["top_clusters"]) == [1, 3]
    recipe = sampling_recipe(calibrate_mixture(meta["sft_task_supervised_tokens"], {"SmolTalk": 1}),
                             field="task", source_fingerprint=meta["sft_resume"]["data_fingerprint"],
                             max_exposures=2)
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    args.append(f"--sft-sampling-recipe={path}")
    run(full)
    run(part, crash=True)
    run(part, resume=True)
    states = [load_checkpoint_with_tokenizer(p / directory, 2, torch.device("cpu"), load_optimizer=True)
              for p in (full, part)]
    for index in (0, 1):
        _assert_identical(states[0][index], states[1][index])
    legacy = [[normalized_content_hash(chats[i]) for i in (4, 2, 3, 1)]]
    old = hashlib.sha256(json.dumps(legacy, separators=(",", ":")).encode()).hexdigest()
    for _, _, metadata, _ in states:
        config = metadata["sft_resume"]["config"]
        assert config["sampling_recipe_sha256"] == recipe["recipe_sha256"]
        assert config["content_cluster_map_sha256"] != old
        assert metadata["sft_task_supervised_tokens"] == {"SmolTalk": 4 * 49}
        top = metadata["sft_content_exposures"]["top_clusters"]
        assert {c["content_cluster"]: c["exposures"] for c in top} == {key: 2 for key in legacy[0]}
    _assert_identical(states[0][2]["sft_resume"]["rank_states"], states[1][2]["sft_resume"]["rank_states"])
