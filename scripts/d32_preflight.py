"""One or two bounded D32 BASE updates, or an isolated optimizer capacity diagnostic."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from nanochat.tokenizer import get_tokenizer
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser


SPEC = json.loads(Path("runs/d32_preflight.json").read_text())


def resolve(plan, vocab):
    stage = plan["stages"][1]
    args = base_parser().parse_args(stage["args"])
    model = preview_model(args, vocab, "bfloat16")
    c = model.config
    shape = (c.text_profile, c.n_layer, c.n_embd, c.n_head, c.n_kv_head, c.ffn_activation,
             c.ffn_hidden_dim, c.dsa_top_k, c.dsa_score_gap, c.sequence_len, c.vocab_size,
             args.matrix_optimizer, args.total_batch_size, args.independent_documents is not False,
             args.fim_rate, args.attention_backend, model.num_scaling_params()["total"])
    if shape != ("native", 32, SPEC["width"], 16, 16, "swiglu", SPEC["ffn"], 128, 4,
                 SPEC["context"], 32768, "muon", SPEC["input_tokens"], True, .1, "sdpa",
                 SPEC["parameters"]) or stage["steps"] != 131072:
        raise ValueError(f"Unexpected D32 contract: {shape}")
    return model, stage


def optimizer_probe(model, chunk):
    model.to_empty(device="cuda")
    model.init_weights()
    opt = model.setup_optimizer()
    opt.muon_update_chunk = chunk
    for p in model.parameters():
        p.grad = torch.randn_like(p)*1e-5
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        opt.step()
        torch.cuda.synchronize()
        stats = dict(status="completed", seconds=time.perf_counter()-start, **opt.last_step_stats)
    except torch.cuda.OutOfMemoryError:
        stats = dict(status="OOM")
    print(json.dumps(dict(kind="optimizer_only", chunk=chunk, **stats,
                          allocated=torch.cuda.max_memory_allocated(),
                          reserved=torch.cuda.max_memory_reserved())), flush=True)
    return int(stats["status"] != "completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--optimizer-only", action="store_true")
    parser.add_argument("--chunk", type=int, default=SPEC["probe"]["muon_update_chunk"])
    parser.add_argument("--micro", type=int, choices=SPEC["microbatches"], default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=int, choices=(1,))
    mode.add_argument("--continuous", action="store_true", help="Two updates, retaining the step 1 save")
    parser.add_argument("--standard", action="store_true")
    opts = parser.parse_args()
    if opts.chunk < 0 or opts.chunk == 1 or (not opts.optimizer_only and not opts.data):
        parser.error("Provide chunk 0 or >=2 and a BASE data directory for training")
    if not torch.cuda.is_bf16_supported() or "A100" not in torch.cuda.get_device_name():
        parser.error("Requires an A100 with BF16")
    plan = json.loads(opts.plan.read_text())
    torch.manual_seed(SPEC["seed"])
    vocab = 32768 if opts.optimizer_only else get_tokenizer().get_vocab_size()
    model, stage = resolve(plan, vocab)
    print(json.dumps(dict(vocab=vocab, flops_per_token=model.estimate_flops(),
                          params=model.num_scaling_params()["total"])), flush=True)
    if opts.optimizer_only:
        return optimizer_probe(model, opts.chunk)
    root = Path(os.environ["NANOCHAT_BASE_DIR"])
    tag = f"d32-{'standard' if opts.standard else 'whole'}-m{opts.micro}-c{opts.chunk}"
    if not opts.resume and (root / "base_checkpoints" / tag).exists():
        raise FileExistsError("Use a fresh preflight directory")
    # Keep the original LR/decay horizon. The BASE grid pause publishes a checkpoint
    # after one complete update, including the unconsumed next packed batch.
    env = dict(os.environ, NANOCHAT_GRID_CHUNK="2" if opts.continuous else "1",
               NANOCHAT_TRIAL_RESULT=str(root / f"{tag}.trial"),
               NANOCHAT_DTYPE="bfloat16", TORCH_COMPILE_DISABLE="1", WANDB_MODE="disabled")
    flags = [s for s in stage["args"] if not s.startswith(("--dataset-path=", "--device-batch-size=",
                                                         "--eval-every=", "--compute-dtype=",
                                                         "--full-sequence-backend="))]
    backend = "standard" if opts.standard else SPEC["probe"]["full_sequence_backend"]
    flags += [f"--num-iterations={stage['steps']}", f"--dataset-path={opts.data.resolve()}",
              f"--model-tag={tag}", f"--device-batch-size={opts.micro}", "--compute-dtype=bfloat16",
              f"--model-seed={SPEC['seed']}", "--run=dummy", "--eval-every=1",
              f"--muon-update-chunk={opts.chunk}", f"--full-sequence-backend={backend}"]
    if opts.resume:
        flags.append(f"--resume-from-step={opts.resume}")
    return subprocess.call([sys.executable, "-u", "-m", "scripts.base_train", *flags], env=env)


if __name__ == "__main__":
    sys.exit(main())
