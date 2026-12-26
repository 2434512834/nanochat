"""Exercise the real token-based trainers without a global batch override."""
import json


def test_single_rank_preview_matches_batch_default():
    from scripts.model_scale import estimate
    from scripts.training_cli import base_parser

    args = base_parser().parse_args(["--device-batch-size=3", "--max-seq-len=128", "--num-iterations=2"])
    assert estimate(args, 512)["tokens"] == 3 * 128 * 2
    args.total_batch_size = 768
    assert estimate(args, 512)["tokens"] == 768 * 2


def test_base_defaults_to_one_microbatch(tmp_path, monkeypatch):
    from test_base_four_step_resume import _prepare, _OBSERVE, base

    root, _, args = _prepare(tmp_path, monkeypatch, _OBSERVE)
    args.remove("--total-batch-size=16")
    result = base._run_training(args, base_dir=root, send_signal=False)
    assert result.returncode == 0, result.stdout + result.stderr
    for step in range(1, 5):
        observed = json.loads((root / f"observed-{step}.json").read_text())
        assert len(observed["consumed"]) == 1
    meta = json.loads((root / "base_checkpoints/trajectory/meta_000004.json").read_text())
    assert meta["training_schedule"]["total_batch_size"] == 8


def test_sft_does_not_inherit_base_accumulation(tmp_path):
    from test_sft_trajectory import _prepare_run, _run

    args, root, _ = _prepare_run(tmp_path, False)
    args.remove("--total-batch-size=64")
    result = _run(args, root)
    assert result.returncode == 0, result.stdout + result.stderr
    meta = json.loads((root / "chatsft_checkpoints/trajectory/meta_000002.json").read_text())
    assert meta["sft_resume"]["config"]["total_batch_size"] == 64
