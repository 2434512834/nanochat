"""Screen LCCC Transformer width, depth and GQA under a CUDA memory limit."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from scripts.train_lccc_width24 import run

CONTEXT = 256
BATCH = 16
SEED = 1729
LAYOUTS = ((24, 24, 2), (48, 12, 6), (96, 6, 12))
GQA = (2, 4)
VALIDATION = re.compile(r"Step (\d+) \| Validation bpb: ([\d.]+)")
MEMORY = re.compile(r"allocated: ([\d.]+)\s*MiB\s*\|\s*reserved: ([\d.]+)\s*MiB")
TEST = re.compile(r"LCCC test assistant bpb: ([\d.]+)")


def save(root, report):
    path = root / "report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def metrics(root, module, family, tag):
    log = (root / f"{module}.log").read_text(encoding="utf-8")
    validation = [dict(step=int(s), bpb=float(v)) for s, v in VALIDATION.findall(log)]
    memory = MEMORY.findall(log)
    if not validation or not memory:
        raise ValueError(f"{module} did not publish validation and CUDA peak statistics")
    labels = json.loads((root / family / tag / "labels.json").read_text(encoding="utf-8"))
    final = labels["final"]["step"]
    metadata = json.loads((root / family / tag / f"meta_{final:06d}.json").read_text(encoding="utf-8"))
    test = TEST.findall(log)
    best = min(validation, key=lambda row: row["bpb"])
    return dict(validation=validation, final=validation[-1], best_validation=best,
                peak_allocated_mib=float(memory[-1][0]), peak_reserved_mib=float(memory[-1][1]),
                test_bpb=float(test[-1]) if test else None, checkpoint_id=metadata["checkpoint_id"],
                model_config=metadata["model_config"],
                early_stopping=metadata.get("sft_resume", {}).get("early_stop_state"))


def train_arm(root, dataset, reference, layout, kv, base_steps, sft_steps, *, sft_dataset, memory_limit, test):
    width, depth, head_dim = layout
    tag = f"w{width}-d{depth}-gqa{kv}"
    root.mkdir()
    shutil.copytree(reference / "tokenizer", root / "tokenizer")
    tokens = CONTEXT * BATCH
    common = ("--device-type", "cuda", "--compute-dtype", "float32", "--attention-backend", "sdpa",
              "--model-tag", tag, "--max-seq-len", CONTEXT, "--device-batch-size", BATCH,
              "--total-batch-size", tokens, "--eval-tokens", 8 * tokens)
    run(root, "scripts.base_train", *common, "--dataset-path", dataset, "--depth", depth,
        "--aspect-ratio", width // depth, "--head-dim", head_dim, "--attention", f"gqa-{kv}",
        "--ffn-activation", "relu2", "--ffn-hidden-dim", 4 * width, "--ffn-align", 8,
        "--window-pattern", "L", "--independent-documents", "--reset-document-positions",
        "--num-iterations", base_steps, "--warmup-steps", 40, "--eval-every", 200,
        "--save-every", 400, "--core-metric-every=-1", "--sample-every=-1",
        "--packing-buffer-size", 128, "--model-seed", SEED, "--data-shuffle-seed", SEED)
    base = metrics(root, "base_train", "base_checkpoints", tag)
    print(f"{tag} BASE {base['final']['bpb']:.4f} BPB, reserved {base['peak_reserved_mib']:.0f} MiB", flush=True)
    if base["peak_reserved_mib"] > memory_limit:
        return dict(status="over_memory_limit", base=base)
    run(root, "scripts.chat_sft", *common, "--sft-dataset-path", sft_dataset,
        "--model-step", base_steps, "--num-iterations", sft_steps, "--load-optimizer", 0,
        "--sft-shuffle-seed", SEED, "--isolate-conversations", 1, "--reset-conversation-positions", 1,
        "--eval-every", 200, "--sft-test-tokens", 8 * tokens if test else 0, "--chatcore-every=-1",
        "--mmlu-epochs", 0, "--gsm8k-epochs", 0, "--min-val-examples", 32,
        "--min-val-task-examples", 32, "--min-val-targets", 2048, "--save-every", 400,
        "--early-stop-patience", 5 if test else 0, "--early-stop-min-delta", 0.002)
    sft = metrics(root, "chat_sft", "chatsft_checkpoints", tag)
    for phase in (base, sft):
        cfg = phase["model_config"]
        if (cfg["n_embd"], cfg["n_layer"], cfg["n_head"], cfg["n_kv_head"]) != (
            width, depth, width // head_dim, kv
        ):
            raise ValueError(f"{tag} checkpoint architecture differs from the requested configuration")
    print(f"{tag} SFT {sft['final']['bpb']:.4f} BPB, reserved {sft['peak_reserved_mib']:.0f} MiB", flush=True)
    state = "complete" if sft["peak_reserved_mib"] <= memory_limit else "over_memory_limit"
    return dict(status=state, base=base, sft=sft)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--memory-limit-mib", type=float, default=2124)
    parser.add_argument("--layout", nargs=3, type=int, metavar=("WIDTH", "DEPTH", "HEAD_DIM"),
                        action="append", help="Override the tested width/depth/head dimension list")
    parser.add_argument("--sft-dataset", type=Path, help="Defaults to the reference run's multi-turn split")
    parser.add_argument("--base-steps", type=int, default=400)
    parser.add_argument("--sft-steps", type=int, default=200)
    parser.add_argument("--confirm", nargs=2, type=int, metavar=("BASE_STEPS", "SFT_STEPS"))
    args = parser.parse_args()
    layouts = args.layout or LAYOUTS
    for width, depth, head_dim in layouts:
        if (min(width, depth, head_dim) <= 0 or width < 24 or width % depth
                or head_dim % 2 or width % head_dim or width // head_dim % 4
                or width // head_dim <= 4):
            parser.error("each layout must have exact width and more than four Q heads divisible by four")
    root, dataset, reference = map(Path.resolve, (args.root, args.dataset, args.reference))
    sft_dataset = args.sft_dataset.resolve() if args.sft_dataset else reference / "multiturn"
    root.mkdir(parents=True, exist_ok=False)
    report = dict(memory_limit_mib=args.memory_limit_mib, batch=BATCH, context=CONTEXT, seed=SEED,
                  base_steps=args.base_steps, sft_steps=args.sft_steps, dataset=str(dataset),
                  sft_dataset=str(sft_dataset), arms={})
    save(root, report)
    for width, depth, head_dim in layouts:
        for kv in GQA:
            tag = f"w{width}-d{depth}-gqa{kv}"
            record = dict(width=width, depth=depth, query_heads=width//head_dim, kv_heads=kv)
            try:
                record.update(train_arm(root / tag, dataset, reference, (width, depth, head_dim),
                                        kv, args.base_steps, args.sft_steps,
                                        sft_dataset=sft_dataset, memory_limit=args.memory_limit_mib, test=False))
            except (subprocess.CalledProcessError, ValueError, FileNotFoundError) as error:
                print(f"{tag} failed: {error}", flush=True)
                record.update(status="failed", error=str(error))
            report["arms"][tag] = record
            save(root, report)
    eligible = [tag for tag, arm in report["arms"].items() if arm["status"] == "complete"]
    if eligible:
        winner = min(eligible, key=lambda tag: report["arms"][tag]["sft"]["final"]["bpb"])
        report["winner"] = winner
        save(root, report)
        if args.confirm:
            winner_row = report["arms"][winner]
            width, depth, kv = (winner_row[key] for key in ("width", "depth", "kv_heads"))
            layout = next(layout for layout in layouts if tuple(layout[:2]) == (width, depth))
            report["confirmation"] = train_arm(root / f"{winner}-confirmation", dataset, reference,
                                               layout, kv, *args.confirm,
                                               sft_dataset=sft_dataset, memory_limit=args.memory_limit_mib, test=True)
    save(root, report)


if __name__ == "__main__":
    main()
