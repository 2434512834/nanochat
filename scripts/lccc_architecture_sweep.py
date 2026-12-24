"""Screen LCCC Transformer width, depth and GQA under a CUDA memory limit."""

import argparse
import json
from pathlib import Path
import math
import re
import statistics
from dataclasses import asdict, dataclass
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
    rates = [int(s.replace(",", "")) for s in re.findall(r"(?:input|supervised) tok/sec: ([\d,]+)", log)]
    if validation[-1]["step"] != final:
        raise ValueError(f"{module} final validation does not match checkpoint step")
    best = min(validation, key=lambda row: row["bpb"])
    return dict(median_tokens_per_second=statistics.median(rates) if rates else None,
                throughput_unit="input" if module == "base_train" else "supervised",
                validation=validation, final=validation[-1], best_validation=best,
                peak_allocated_mib=float(memory[-1][0]), peak_reserved_mib=float(memory[-1][1]),
                test_bpb=float(test[-1]) if test else None, checkpoint_id=metadata["checkpoint_id"],
                model_config=metadata["model_config"],
                early_stopping=metadata.get("sft_resume", {}).get("early_stop_state"))


@dataclass(frozen=True)
class Arm:
    width: int
    depth: int
    head_dim: int
    kv_heads: int
    ffn_hidden_dim: int
    activation: str

    @property
    def tag(self):
        return (f"w{self.width}-d{self.depth}-hd{self.head_dim}-gqa{self.kv_heads}"
                f"-ffn{self.ffn_hidden_dim}-{self.activation}")

    def estimate(self, vocab_size):
        import torch
        from nanochat.gpt import GPT, GPTConfig
        with torch.device("meta"):
            model = GPT(GPTConfig(sequence_len=CONTEXT, vocab_size=vocab_size, n_embd=self.width,
                                  n_layer=self.depth, n_head=self.width // self.head_dim,
                                  n_kv_head=self.kv_heads, ffn_hidden_dim=self.ffn_hidden_dim,
                                  ffn_activation=self.activation, window_pattern="L", compute_dtype="float32"))
        return sum(p.numel() for p in model.parameters()), model.estimate_flops()


def train_arm(root, dataset, reference, arm, seed, base_steps, sft_steps, *, sft_dataset, memory_limit, test, patience=0):
    width, depth, head_dim, kv = arm.width, arm.depth, arm.head_dim, arm.kv_heads
    tag = arm.tag
    root.mkdir()
    shutil.copytree(reference / "tokenizer", root / "tokenizer")
    tokens = CONTEXT * BATCH
    common = ("--device-type", "cuda", "--compute-dtype", "float32", "--attention-backend", "sdpa",
              "--model-tag", tag, "--max-seq-len", CONTEXT, "--device-batch-size", BATCH,
              "--total-batch-size", tokens, "--eval-tokens", 8 * tokens)
    run(root, "scripts.base_train", *common, "--dataset-path", dataset, "--depth", depth,
        "--aspect-ratio", width // depth, "--head-dim", head_dim, "--attention", f"gqa-{kv}",
        "--ffn-activation", arm.activation, "--ffn-hidden-dim", arm.ffn_hidden_dim, "--ffn-align", 8,
        "--window-pattern", "L", "--independent-documents", "--reset-document-positions",
        "--num-iterations", base_steps, "--warmup-steps", 40, "--eval-every", 200,
        "--save-every", 400, "--core-metric-every=-1", "--sample-every=-1",
        "--packing-buffer-size", 128, "--model-seed", seed, "--data-shuffle-seed", seed)
    base = metrics(root, "base_train", "base_checkpoints", tag)
    print(f"{tag} BASE {base['final']['bpb']:.4f} BPB, reserved {base['peak_reserved_mib']:.0f} MiB", flush=True)
    if base["peak_reserved_mib"] > memory_limit:
        return dict(status="over_memory_limit", base=base)
    run(root, "scripts.chat_sft", *common, "--sft-dataset-path", sft_dataset,
        "--model-step", base_steps, "--num-iterations", sft_steps, "--load-optimizer", 0,
        "--sft-shuffle-seed", seed, "--isolate-conversations", 1, "--reset-conversation-positions", 1,
        "--eval-every", 200, "--sft-test-tokens", 8 * tokens if test else 0, "--chatcore-every=-1",
        "--mmlu-epochs", 0, "--gsm8k-epochs", 0, "--min-val-examples", 32,
        "--min-val-task-examples", 32, "--min-val-targets", 2048, "--save-every", 400,
        "--early-stop-patience", patience if test else 0, "--early-stop-min-delta", 0.002)
    sft = metrics(root, "chat_sft", "chatsft_checkpoints", tag)
    for phase in (base, sft):
        cfg = phase["model_config"]
        if (cfg["ffn_hidden_dim"], cfg["ffn_activation"]) != (arm.ffn_hidden_dim, arm.activation):
            raise ValueError(f"{tag} checkpoint FFN differs from the requested configuration")
        if (cfg["n_embd"], cfg["n_layer"], cfg["n_head"], cfg["n_kv_head"]) != (
            width, depth, width // head_dim, kv
        ):
            raise ValueError(f"{tag} checkpoint architecture differs from the requested configuration")
    print(f"{tag} SFT {sft['final']['bpb']:.4f} BPB, reserved {sft['peak_reserved_mib']:.0f} MiB", flush=True)
    state = "complete" if sft["peak_reserved_mib"] <= memory_limit else "over_memory_limit"
    return dict(status=state, base=base, sft=sft)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--memory-limit-mib", type=float, default=2124)
    parser.add_argument("--layout", nargs=3, type=int, metavar=("WIDTH", "DEPTH", "HEAD_DIM"),
                        action="append", help="Override the tested width/depth/head dimension list")
    parser.add_argument("--sft-dataset", type=Path, help="Defaults to the reference run's multi-turn split")
    parser.add_argument("--base-steps", type=int)
    parser.add_argument("--sft-steps", type=int)
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Final SFT validation patience (0 disables early stopping)")
    parser.add_argument("--confirm", nargs=2, type=int, metavar=("BASE_STEPS", "SFT_STEPS"))
    parser.add_argument("--ffn-hidden-dim", action="append", type=int)
    parser.add_argument("--activation", action="append", choices=("relu2", "swiglu"))
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--flops", nargs=2, type=float, metavar=("BASE", "SFT"),
                        help="Estimated FLOP ceilings per stage, rounded down to whole steps")
    parser.add_argument("--target-params", type=int, help="Total parameter filter including padded vocabulary")
    parser.add_argument("--param-tolerance", type=float, default=.05)
    parser.add_argument("--plan-only", action="store_true", help="Write meta-model estimates without CUDA training")
    args = parser.parse_args(argv)
    seeds = args.seed or [SEED]
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        parser.error("Seeds must be distinct unsigned 32-bit integers")
    if args.flops and (args.base_steps is not None or args.sft_steps is not None):
        parser.error("Specify step counts or --flops")
    for value in [args.memory_limit_mib, args.target_params, args.base_steps, args.sft_steps,
                  *(args.confirm or []), *(args.flops or [])]:
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error("Budgets and step counts must be positive and finite")
    if not 0 <= args.param_tolerance < 1:
        parser.error("Parameter tolerance must be in [0, 1)")
    arms = {}
    for width, depth, head_dim in args.layout or LAYOUTS:
        if (min(width, depth, head_dim) <= 0 or width < 24 or width % depth
                or head_dim % 2 or width % head_dim or width // head_dim % 4 or width // head_dim <= 4):
            parser.error("Require exact width and more than four query heads divisible by four")
        from nanochat.ffn import resolve_ffn_width
        for activation in args.activation or ["relu2"]:
            for hidden in args.ffn_hidden_dim or [resolve_ffn_width(width, activation, align=8)]:
                if hidden <= 0 or hidden % 8:
                    parser.error("FFN widths must be positive multiples of eight")
                for kv in GQA:
                    arm = Arm(width, depth, head_dim, kv, hidden, activation)
                    if arm.tag in arms:
                        parser.error(f"Duplicate candidate: {arm.tag}")
                    arms[arm.tag] = arm

    from nanochat.tokenizer import RustBPETokenizer
    root, dataset, reference = map(Path.resolve, (args.root, args.dataset, args.reference))
    sft_dataset = args.sft_dataset.resolve() if args.sft_dataset else reference / "multiturn"
    vocab = RustBPETokenizer.from_directory(reference / "tokenizer").get_vocab_size()
    report = dict(memory_limit_mib=args.memory_limit_mib, batch=BATCH, context=CONTEXT, seeds=seeds,
                  dataset=str(dataset), sft_dataset=str(sft_dataset), vocab_size=vocab,
                  target_flops=args.flops, target_params=args.target_params,
                  param_tolerance=args.param_tolerance, arms={})
    for tag, arm in arms.items():
        params, per_token = arm.estimate(vocab)
        cost = per_token * CONTEXT * BATCH
        steps = ([int(limit // cost) for limit in args.flops] if args.flops else
                 [args.base_steps or 400, args.sft_steps or 200])
        status = "planned"
        if args.target_params and abs(params - args.target_params) > args.target_params * args.param_tolerance:
            status = "outside_parameter_budget"
        elif min(steps) < 1:
            status = "insufficient_flops"
        report["arms"][tag] = dict(**asdict(arm), query_heads=arm.width // arm.head_dim,
                                   params=params, flops_per_token=per_token, steps=steps,
                                   input_tokens=[n * CONTEXT * BATCH for n in steps],
                                   estimated_flops=[n * cost for n in steps], status=status, runs={})
    root.mkdir(parents=True, exist_ok=False)
    save(root, report)
    if args.plan_only:
        return
    for tag, record in report["arms"].items():
        if record["status"] != "planned":
            continue
        runs = record["runs"]
        for seed in seeds:
            try:
                result = train_arm(root / f"{tag}-seed{seed}", dataset, reference, arms[tag], seed,
                                   *record["steps"], sft_dataset=sft_dataset,
                                   memory_limit=args.memory_limit_mib, test=False)
            except (subprocess.CalledProcessError, ValueError, OSError, KeyError) as error:
                result = dict(status="failed", error=str(error))
            runs[str(seed)] = result
            save(root, report)
            if result["status"] != "complete":
                record["status"] = result["status"]
                break
        else:
            scores = [r["sft"]["final"]["bpb"] for r in runs.values()]
            record.update(status="complete", mean_bpb=statistics.mean(scores),
                          std_bpb=statistics.pstdev(scores))
        save(root, report)
    eligible = [tag for tag, row in report["arms"].items() if row["status"] == "complete"]
    if not eligible:
        raise SystemExit("No candidate completed within budget. See report.json")
    winner = min(eligible, key=lambda key: report["arms"][key]["mean_bpb"])
    report["winner"] = winner
    save(root, report)
    if args.confirm:
        report["confirmation"] = train_arm(root / f"{winner}-confirmation", dataset, reference,
                                           arms[winner], seeds[0], *args.confirm,
                                           sft_dataset=sft_dataset, memory_limit=args.memory_limit_mib, test=True,
                                           patience=args.early_stop_patience)
        save(root, report)


if __name__ == "__main__":
    main()
