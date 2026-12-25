"""Explicit CPU-only smoke entry point. No downloads or tokenizer training."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from data.zh_skills.publish import publish
from nanochat.training_routes.admission import parse_training_row
from scripts.zh_curriculum import freeze, publish_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditional-embedding", action="store_true")
    parser.add_argument("--tokenizer-dir", type=Path)
    a = parser.parse_args(argv)
    if any(k in os.environ for k in ("RANK", "LOCAL_RANK")) or int(os.getenv("WORLD_SIZE", 1)) != 1:
        parser.error("Run one standalone CPU process")
    os.environ.update(CUDA_VISIBLE_DEVICES="", NANOCHAT_OFFLINE="1", OMP_NUM_THREADS="2")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer, get_tokenizer
    from nanochat.checkpoint_manager import find_last_step, _verify_candidate_checkpoint
    from scripts.sft_cycle import bind, complete

    root = a.output.resolve()
    cfg = parse_training_row(Path("runs/zh_smoke.json").read_bytes())
    tok = (RustBPETokenizer.from_directory(a.tokenizer_dir,
                                           expected_sha256=os.getenv("NANOCHAT_TOKENIZER_SHA256"))
           if a.tokenizer_dir else get_tokenizer())
    root.mkdir(parents=True, exist_ok=False)
    tok.save(root / "tokenizer")
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(root))
    corpus, data, recipe = root / "base", root / "zh", root / "epoch.json"
    publish(cfg["data"], data)
    plan = freeze(cfg, data, tok, tokenizer_dir=root / "tokenizer")
    publish_file(recipe, plan)
    for split, sentence in (("train", "记录图书借阅日期和归还情况。"), ("val", "天气转晴，公园开始开放。")):
        folder = corpus / split
        folder.mkdir(parents=True)
        documents = [f"{sentence}{i}。" for i in range(512)]
        pq.write_table(pa.table({"text": documents}), folder / "part.parquet", row_group_size=32)

    def run(module, *args):
        subprocess.run([sys.executable, "-m", "scripts." + module, *map(str, args)],
                       check=True, env=env)

    tag = "zh-smoke"
    length = cfg["context"]
    cpu = ["--device-type=cpu", "--compute-dtype=float32", "--strict-fp32",
           "--attention-backend=sdpa", "--device-batch-size=1", "--cuda-graph=off",
           "--model-tag=" + tag, f"--max-seq-len={length}", f"--total-batch-size={length}"]
    run("base_train", *cpu, "--depth=2", "--aspect-ratio=64", "--head-dim=32",
        "--attention=gqa-2", "--embedding-precision=C", "--independent-documents",
        "--num-iterations=2", "--warmup-steps=1", "--model-seed=42", "--data-shuffle-seed=42",
        "--eval-every=-1", "--eval-tokens=0", "--core-metric-every=-1", "--sample-every=-1",
        "--packing-buffer-size=8", f"--dataset-path={corpus}")
    stage = dict(mode="sft", args=[*cpu, "--eval-every=2", f"--eval-tokens={length * 12}",
                 "--chatcore-every=-1", "--save-every=1", "--isolate-conversations=1",
                 "--reset-conversation-positions=1"])
    bind(stage, recipe, conditional_embedding=a.conditional_embedding)
    run("chat_sft", *stage["args"], "--init-source=base", "--model-step=2", "--load-optimizer=0",
        "--num-iterations=-1")
    directory = root / "chatsft_checkpoints" / tag
    step = find_last_step(directory, purpose="resume")
    metadata = _verify_candidate_checkpoint(directory, step, purpose="resume")
    if not complete(stage, metadata, step):
        raise RuntimeError("SFT did not consume the frozen epoch")
    run("zh_eval", "--suite", data / "dev.jsonl", "--checkpoint-dir", directory,
        "--step", step, "--device-type=cpu", "--attention-backend=sdpa",
        "--control", "auto" if a.conditional_embedding else "off",
        "--max-new-tokens=16", "--tasks", "text", "style", "binding", "--output", root / "dev.json")


if __name__ == "__main__":
    main()
