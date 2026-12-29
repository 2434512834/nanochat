"""Train a width-24, GQA-4 LCCC-Base dialogue model on one CUDA device."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import load_model_from_dir
from nanochat.dataset import get_parquet_paths
from nanochat.engine import Engine
from nanochat.tokenizer import TOKENIZER_MODES, RustBPETokenizer, tokenizer_sha256

TAG = "lccc-d24-w24-gqa4"
CONTEXT = 256
VOCAB = 8192


def run(root, module, *arguments):
    launch = (
        "import functools, runpy, sys, torch; "
        "torch.compile = functools.partial(torch.compile, backend='eager', disable=True); "
        "module = sys.argv.pop(1); runpy.run_module(module, run_name='__main__', alter_sys=True)"
    )
    command = [sys.executable, "-c", launch, module, *map(str, arguments)]
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_TOKENIZER_DIR=str(root / "tokenizer"), WANDB_MODE="disabled",
               NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    log_path = root / f"{module.rsplit('.', 1)[-1]}.log"
    print(f"{module} -> {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        print(json.dumps(command), file=log, flush=True)
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def select_multiturn(source, target):
    counts = {}
    for split in ("train", "val", "test"):
        directory = target / split
        directory.mkdir(parents=True)
        counts[split] = 0
        for index, path in enumerate(get_parquet_paths(split, source)):
            with pq.ParquetFile(path) as reader:
                columns = [name for name in ("turns", "sample_id") if name in reader.schema_arrow.names]
                writer = None
                try:
                    for batch in reader.iter_batches(batch_size=8192, columns=columns):
                        turns = batch.column(batch.schema.get_field_index("turns"))
                        selected = batch.filter(pc.greater_equal(pc.list_value_length(turns), 4))
                        if not selected.num_rows:
                            continue
                        if writer is None:
                            writer = pq.ParquetWriter(directory / f"{index:05d}.parquet", selected.schema)
                        writer.write_batch(selected, row_group_size=2048)
                        counts[split] += selected.num_rows
                finally:
                    if writer is not None:
                        writer.close()
        if not counts[split]:
            raise ValueError(f"No multi-turn examples in {split}")
        print(f"Multi-turn {split}: {counts[split]:,}", flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-steps", type=int, default=2400)
    parser.add_argument("--sft-steps", type=int, default=3000)
    parser.add_argument("--early-stop-patience", type=int, default=0, help="SFT validation patience (0 disables early stopping)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tokenizer-mode", choices=TOKENIZER_MODES, default="jieba")
    parser.add_argument("--use-prepared", action="store_true", help="Reuse a prepared tokenizer and multi-turn split")
    parser.add_argument("--start-sft", action="store_true", help="Start from the completed BASE checkpoint")
    args = parser.parse_args()
    if min(args.base_steps, args.sft_steps, args.batch) < 1:
        parser.error("steps and batch size must be positive")
    root = args.output.resolve()
    dataset = args.dataset.resolve()
    sft_dataset = root / "multiturn"
    count_path = root / "multiturn_counts.json"
    if args.use_prepared or args.start_sft:
        if (root / "chatsft_checkpoints").exists() or (
            not args.start_sft and (root / "base_checkpoints").exists()
        ):
            parser.error("--use-prepared is for restarting before any checkpoints exist")
        counts = json.loads(count_path.read_text(encoding="utf-8"))
    else:
        root.mkdir(parents=True, exist_ok=False)
        counts = select_multiturn(dataset, sft_dataset)
        count_path.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    tokenizer_dir = root / "tokenizer"
    if not args.start_sft:
        run(root, "scripts.tok_train", "--dataset-path", dataset, "--mode", args.tokenizer_mode,
            "--output-dir", tokenizer_dir, "--max-chars", 2000000, "--vocab-size", VOCAB, "--seed", 1729)
        digest = tokenizer_sha256(RustBPETokenizer.from_directory(tokenizer_dir))
    slots = args.batch * CONTEXT
    common = ("--device-type", "cuda", "--compute-dtype", "float32", "--attention-backend", "sdpa",
              "--model-tag", TAG, "--max-seq-len", CONTEXT, "--device-batch-size", args.batch,
              "--total-batch-size", slots, "--eval-tokens", 8 * slots)
    if not args.start_sft:
        run(root, "scripts.base_train", *common,
            "--tokenizer-dir", tokenizer_dir, "--tokenizer-sha256", digest,
            "--dataset-path", dataset, "--depth", 24,
            "--aspect-ratio", 1, "--head-dim", 2, "--attention", "gqa-4", "--ffn-activation", "relu2",
            "--ffn-hidden-dim", 96, "--ffn-align", 8, "--window-pattern", "L",
            "--num-iterations", args.base_steps, "--warmup-steps", 40,
            "--eval-every", 200, "--save-every", 400, "--core-metric-every=-1", "--sample-every=-1",
            "--packing-buffer-size", 128, "--model-seed", 1729, "--data-shuffle-seed", 1729)
    run(root, "scripts.chat_sft", *common,
        "--sft-dataset-path", sft_dataset, "--model-step",
        args.base_steps, "--num-iterations", args.sft_steps, "--load-optimizer", 0,
        "--sft-shuffle-seed", 1729,
        "--eval-every", 200, "--sft-test-tokens", 8 * slots, "--chatcore-every=-1",
        "--mmlu-epochs", 0, "--gsm8k-epochs", 0,
        "--early-stop-patience", args.early_stop_patience, "--early-stop-min-delta", 0.002, "--min-val-examples", 32,
        "--min-val-task-examples", 32, "--min-val-targets", 2048, "--save-every", 400)

    family = root / "chatsft_checkpoints"
    labels = json.loads((family / TAG / "labels.json").read_text(encoding="utf-8"))
    best = labels.get("best")
    final = labels.get("final")
    step = (best or final or {}).get("step")
    model, tokenizer, metadata = load_model_from_dir(
        family, torch.device("cuda"), "eval", model_tag=TAG, step=step, attention_backend="sdpa")
    conversation = {"messages": [
        {"role": "user", "content": "你平时下班后喜欢做什么？"},
        {"role": "assistant", "content": "我喜欢去公园散步。"},
        {"role": "user", "content": "下雨的时候呢？"},
        {"role": "assistant", "content": ""},
    ]}
    prompt = tokenizer.render_for_completion(conversation)
    tokens, _, generation = Engine(model, tokenizer).generate_batch(
        prompt, max_tokens=48, temperature=0, enable_tools=False, return_metadata=True)
    result = dict(model_config=metadata["model_config"], checkpoint_id=metadata["checkpoint_id"],
                  selection=labels, counts=counts, dialogue=conversation["messages"][:-1],
                  reply=tokenizer.decode(tokens[0][len(prompt):]), generation=generation[0])
    (root / "dialogue-test.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print(f"Completed {root}", flush=True)


if __name__ == "__main__":
    main()
