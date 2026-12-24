"""Use upstream test fixtures and the real BASE entry point to verify the native FFN after resume."""
import torch


def test_native_base_checkpoint_without_refinement(tmp_path):
    from test_base_signal_resume import _make_tokenizer, _write_shard, _run_training
    from nanochat.checkpoint_manager import build_model
    base, data = tmp_path/"work", tmp_path/"dataset"
    _make_tokenizer(base/"tokenizer")
    _write_shard(data/"train"/"sample.parquet",offset=0)
    _write_shard(data/"val"/"sample.parquet",offset=100)
    common=["--device-type=cpu","--attention-backend=sdpa","--depth=2","--aspect-ratio=64",
            "--head-dim=32","--attention=gqa-2","--window-pattern=L","--max-seq-len=8",
            "--ffn-align=64","--ffn-activation=swiglu","--device-batch-size=1","--independent-documents",
            "--total-batch-size=8","--num-iterations=2","--packing-buffer-size=4","--eval-every=-1",
            "--eval-tokens=0","--core-metric-every=-1","--sample-every=-1","--save-every=1",
            "--model-tag=extra",f"--dataset-path={data}"]
    first = _run_training(common+["--depth-init=identity"],
                          base_dir=base,send_signal=True)
    assert first.returncode == 0, first.stdout+first.stderr
    second = _run_training(common+["--resume-from-step=1"],base_dir=base,send_signal=False)
    assert second.returncode == 0, second.stdout+second.stderr
    m,_,_=build_model(base/"base_checkpoints"/"extra",2,torch.device("cpu"),"eval")
    assert m.config.depth_init == "identity"
    assert all(not hasattr(block, "refine") for block in m.transformer.h)
    assert m.transformer.h[0].mlp.c_proj.weight.abs().max().item() > 0
