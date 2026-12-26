"""CLI options shared by the training entry points."""

import argparse
import os
import sys
from pathlib import Path

from nanochat.attention.config import (
    ATTENTION_CHOICES, DEFAULT_TRAIN_ATTENTION as DEFAULT_TRAIN_ATTENTION,
    GQA_KV_HEADS as GQA_KV_HEADS, VENDORS,
)
from nanochat.dataset import add_dataset_path_argument
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.model_config import FFN_ACTIVATIONS
from nanochat.ffn import parse_expansion
from nanochat.training_config import BASE_DEFAULT_DATA_RATIO
from nanochat.training_generation import add_training_generation
from nanochat.training_routes.architecture import architecture_options
from nanochat.training_routes.fim import fim_options
from nanochat.training_routes.recompute import memory_options
from nanochat.training_routes.decay import lr_number

def lr_phases(raw):
    import json
    import math
    points = json.loads(raw, parse_float=lr_number)
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("Expected two or more [progress, multiplier] pairs")
    last = -1
    for point in points:
        if not isinstance(point, list) or len(point) != 2 or not all(
                type(x) in (float, int) and math.isfinite(x) for x in point):
            raise ValueError("Invalid phase")
        progress, scale = point
        if not last < progress <= 1 or scale < 0:
            raise ValueError("Invalid progress or multiplier")
        last = progress
    if points[0][0] != 0 or last != 1:
        raise ValueError("Schedule must cover [0,1]")
    return points


def phase_multiplier(points, step, steps):
    fraction = min(1., step / max(1, steps-1))
    for (left, a), (right, b) in zip(points, points[1:]):
        if fraction <= right:
            ratio = (fraction-left)/(right-left)
            value = a + (b-a) * ratio
            # Preserve historical arithmetic except for cancellation of a positive endpoint.
            return b if value == 0 and fraction == right and b > 0 else value
    raise ValueError("Invalid schedule")


def validate_base_lr(args, steps, rates):
    """Validate the discrete updates, including peaks between two optimizer steps."""
    import math
    from nanochat.training_routes.decay import base_lr_multiplier
    if args.lr_phases:
        # Each segment is affine. Only the grid points bracketing its ends
        # can maximize it, even when a whole segment is never sampled.
        indices = {index for progress, _ in args.lr_phases
                   for index in (math.floor(progress * (steps - 1)), math.ceil(progress * (steps - 1)))}
        indices.update(i + delta for i in tuple(indices) for delta in (-1, 1)
                       if 0 <= i + delta < steps)
        scales = [phase_multiplier(args.lr_phases, i, steps) for i in indices]
    else:
        start = steps - round(args.warmdown_ratio * steps)
        indices = {0, steps - 1, start - 1, start, steps - 2, args.warmup_steps}
        scales = [base_lr_multiplier(i, steps, args.warmup_steps, args.warmdown_ratio,
                                     args.final_lr_frac, args.lr_decay)
                  for i in indices if 0 <= i < steps]
    from nanochat.training_routes.decay import check_stage_lr
    active = [x for x in scales if x != 0]
    rates = [r for r in rates if r != 0]
    if not rates or not active or not all(math.isfinite(x) and x > 0 for x in rates + active):
        raise ValueError("BASE needs a positive finite FP32 learning rate on at least one actual update")
    try:
        check_stage_lr(max(rates) * max(active), min(rates) * min(active))
    except ValueError as error:
        raise ValueError("BASE learning rate is unsafe on an actual update in an active group") from error


def cli_supplied(name):
    option = "--" + name.replace("_", "-")
    return any(arg == option or arg.startswith(option + "=") for arg in sys.argv[1:])


def _add_common_options(parser):
    from nanochat.gpu_profiles.cli import add_gpu_model
    add_gpu_model(parser)
    parser.add_argument("--continual-config", help="Shared domain replay and regression policy JSON")
    add_attention_backend_argument(parser, training=True)
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--max-fp16-retries", type=int, default=3, help="maximum whole-window retries after FP16 overflow")
    parser.add_argument("--max-grad-norm", type=float, default=None,
                        help="optional global norm clipping threshold after gradient reduction (default: monitor only)")
    parser.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float16", "float32"),
                        default=os.getenv("NANOCHAT_TRAIN_DTYPE"),
                        help="Training precision (default: NANOCHAT_TRAIN_DTYPE or auto)")
    parser.add_argument("--strict-fp32", action="store_true", help="disable TF32 when using float32")
    memory_options(parser)


def add_ffn_options(parser):
    parser.add_argument("--ffn-activation", choices=FFN_ACTIVATIONS,
                        help="Override the fresh training activation. Resumes use the saved architecture.")
    width = parser.add_mutually_exclusive_group()
    width.add_argument("--ffn-expansion", type=parse_expansion,
                       help="Positive ratio or fraction. Default 8/3 for SwiGLU, 4 for other activations.")
    width.add_argument("--ffn-hidden-dim", type=int, help="Exact aligned hidden width")
    parser.add_argument("--ffn-align", type=int, help="FFN alignment multiple (default 128)")


def base_parser():
    from nanochat.gpu_profiles.cli import add_optimizations
    parser = argparse.ArgumentParser(description="Pretrain base model", allow_abbrev=False)
    parser.add_argument("--expert-parallel", action="store_true", help="Shard MoE experts across torchrun ranks")
    _add_common_options(parser)
    add_optimizations(parser)
    parser.add_argument("--fa2-deterministic", action=argparse.BooleanOptionalAction,
                        help="Require deterministic backward on packed full FA2")
    parser.add_argument("--fa2-mode", choices=("full", "chunked", "merged-graph"), default="full",
                        help="Default full FA2. For continuous sequences (--no-independent-documents), "
                             "choose chunked or merged-graph (chunked forward, merged backward, CUDA Graphs).")
    parser.add_argument("--fa2-chunk-size", type=int, default=256, help="Queries per FA2 segment (default 256)")
    parser.add_argument("--full-sequence-backend", choices=("standard", "torch", "fla",
                                                           "experimental-indexed", "experimental-compact"),
                        help="Select standard or whole-sequence execution. Fresh continuous BF16 "
                             "native hybrid runs on one RTX 4060 use torch or FLA automatically. "
                        "FLA requires fla-core. Experimental DSA modes require single-GPU BF16 eager "
                        "execution and non-deterministic training. Resume inherits the checkpoint policy.")
    add_dataset_path_argument(parser)
    # Runtime
    parser.add_argument("--timing-warmup-steps", type=int, default=11, help="training steps excluded from timing after each launch or resume")
    parser.add_argument("--profile-compile", action="store_true", help="log PyTorch compilation and CUDA graph capture time by phase")
    parser.add_argument("--train-profile-dir", type=str, default=None, help="write a live training-step profiler trace here, per rank")
    parser.add_argument("--train-profile-steps", type=int, default=3, help="successful optimizer steps in the profiler trace after its warmup")
    parser.add_argument("--gpu-budget-hours", type=float, default=None, help="optional total campaign GPU-hour cap, including prior runs and this launch")
    parser.add_argument("--budget-spent-gpu-hours", type=float, default=None, help="GPU hours charged to prior campaign runs; on resume defaults to checkpoint ledger")
    parser.add_argument("--budget-reserve-seconds", type=float, default=300.0, help="wall seconds reserved for final evaluation and checkpoint")
    parser.add_argument("--budget-expected-step-seconds", type=float, default=0.0, help="conservative wall-time bound for a full optimizer step before calibration")
    parser.add_argument("--model-seed", type=int, default=None, help="seed used for new model weight initialization (default: 42; restored from checkpoint on resume)")
    parser.add_argument("--native-ablation", choices=("smear", "backout", "resid", "x0"),
                        help="BASE experiment only: freeze one native coefficient at its neutral value")
    parser.add_argument("--data-shuffle-seed", type=int, default=None, help="Base train data shuffle seed (default: 42 for new runs; checkpoint value on resume)")
    parser.add_argument("--shuffle-buffer-size", type=int, help="Maximum documents per shuffle window (4096, 0 disables)")
    parser.add_argument("--shuffle-active-groups", type=int, help="Maximum row groups per window (4)")
    parser.add_argument("--shuffle-buffer-bytes", type=int, help="Estimated payload budget per window (256 MiB, minimum one raw batch)")
    parser.add_argument("--packing-buffer-size", type=int, default=None, help="Best-Fit document buffer size (default: 1000; checkpoint value on resume)")
    parser.add_argument("--row-group-cache-mib", type=int, default=None,
                        help="experimental decoded Parquet text cache per rank in MiB (default: off, inherited on resume)")
    parser.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the CPU ring buffer (default on Linux CUDA)")
    parser.add_argument("--bad-sample-policy", choices=("error", "skip"), default=None,
                        help="how to handle invalid Parquet text/tokenizer rows (default: error; checkpoint value on resume)")
    parser.add_argument("--max-document-chars", type=int, default=None, help="optional character limit before tokenization")
    parser.add_argument("--max-document-tokens", type=int, default=None, help="optional encoded document length limit")
    parser.add_argument("--fair-packing", action=argparse.BooleanOptionalAction, default=None,
                        help="Round-robin long documents and track source exposure")
    parser.add_argument("--context-overlap", type=int, default=None,
                        help="Replay this many masked body tokens at each continuation (default 0)")
    parser.add_argument("--long-doc-fraction", type=float, default=None,
                        help="Soft row scheduling target for fresh body tokens from documents longer than T")
    parser.add_argument("--track-packed-refs", action=argparse.BooleanOptionalAction, default=None,
                        help="record physical document references and per-source supervised tokens in checkpoints")
    parser.add_argument("--exposure-audit-dir", type=str, default=None,
                        help="optional per-rank SQLite directory for exact successful-update sample exposure audit")
    parser.add_argument("--reject-cross-split-duplicates", action="store_true", default=True,
                        help="require the mandatory BASE split isolation audit (enabled by default)")
    parser.add_argument("--independent-documents", action=argparse.BooleanOptionalAction, default=None,
                        help="isolate packed documents in attention and Smear, and mask cross-document BOS targets (default: on for new runs; checkpoint policy on resume)")
    parser.add_argument("--reset-document-positions", action=argparse.BooleanOptionalAction, default=None,
                        help="experimental: restart RoPE positions at each packed document (requires independent documents)")
    # FP8 training
    parser.add_argument("--fp8", action="store_true", help="enable FP8 training on a supported CUDA GPU")
    parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["tensorwise"], help="FP8 scaling recipe (only tensorwise is implemented)")
    # Model architecture
    parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
    parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
    parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
    parser.add_argument("--attention", choices=ATTENTION_CHOICES,
                        help=f"Default {DEFAULT_TRAIN_ATTENTION}, inherit on resume. Experimental references: "
                        + ", ".join(f"{key} ({name})" for key, name in VENDORS.items()))
    parser.add_argument("--sparse-budget", type=int,
                        help="Selected tokens, blocks or compressed entries by attention family (default 128)")
    parser.add_argument("--qsa-budget", type=int, help="GDN+QSA completed-block token budget (multiple of 4, default 128)")
    parser.add_argument("--dsa-top-k", type=int, help="Keys per query for DSA (default 128, minimum 2)")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
    parser.add_argument("--length-warmup", help="steps:0=2048,40=4096,... or aligned tokens:0=2048,...")
    parser.add_argument("--gap-every", type=int, default=0, help="Sample BASE layer and spike metrics every N updates")
    parser.add_argument("--window-pattern", type=str, default="L", help="sliding window pattern tiled across layers: L=full, S=quarter context (e.g. 'SSL')")
    parser.add_argument("--long-window", type=int, default=None, help="optional full attention window; must cover training sequence length")
    parser.add_argument("--short-window", type=int, default=None, help="optional short attention window; defaults to a tiled quarter of the long window")
    add_ffn_options(parser)
    parser.add_argument("--embedding-precision", choices=("A", "C"), default=None,
                        help="Embedding weights and AdamW moments under BF16 training: A (default) uses BF16, C uses FP32")
    # Training horizon (only one used, in order of precedence)
    parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
    parser.add_argument("--target-flops", type=float, default=-1.0, help="estimated FLOPs cap, rounded down to complete updates (-1 = disable)")
    parser.add_argument("--target-param-data-ratio", type=float, default=BASE_DEFAULT_DATA_RATIO, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
    # Optimization
    parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
    parser.add_argument("--total-batch-size", type=int, default=None, help="global tokens per update (default: one global microbatch, -1: opt into automatic scaling)")
    parser.add_argument("--embedding-lr", type=lr_number, default=0.3, help="learning rate for embedding parameters (Adam)")
    parser.add_argument("--unembedding-lr", type=lr_number, default=0.008, help="learning rate for unembedding parameters (Adam)")
    parser.add_argument("--matrix-optimizer", choices=("muon", "adamw"), default="muon",
                        help="Transformer matrix optimizer. Embeddings, LM head and scalars always use AdamW")
    parser.add_argument("--weight-decay", type=float, default=0.28, help="scheduled weight decay for Transformer matrices")
    parser.add_argument("--matrix-lr", type=lr_number, default=0.02, help="learning rate for Transformer matrices before batch scaling")
    parser.add_argument("--muon-ns-steps", type=int, choices=(1, 2, 3, 4, 5, 8), default=5)
    parser.add_argument("--muon-update-chunk", type=int, default=0,
                        help="Preflight only: single-rank Muon group chunk, 0 (default) or >=2")
    parser.add_argument("--gdn-qkv-split", choices=("whole", "projection", "head"), default="whole",
                        help="GDN QKV Muon orthogonalization boundary")
    parser.add_argument("--scalar-lr", type=lr_number, default=0.5, help="learning rate for scalars and smear/backout parameters")
    parser.add_argument("--lr-phases", type=lr_phases, help="Override LR curve with JSON [progress, multiplier] points")
    parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=lr_number, default=0.05, help="final LR as fraction of initial LR")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
    # Evaluation
    parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
    parser.add_argument("--residual-gate-probe-every", type=int, default=0,
                        help="Log learned residual gains, rank-local gradients and sampled weight updates "
                             "or four-stream read/write gates every N committed updates (0 disables)")
    parser.add_argument("--residual-gate-probe-tokens", type=int, default=128,
                        help="Maximum input tokens from one row for the scheduled gate probe")
    parser.add_argument("--eval-final-only", action="store_true",
                        help="evaluate val bpb only at the final step when validation is enabled")
    parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
    parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
    parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
    add_training_generation(parser, "sample", 16, None)
    parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
    parser.add_argument("--save-every-seconds", type=float, default=0.0,
                        help="also save after this many wall seconds since the last published checkpoint (0=off)")
    # Output
    parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")

    architecture_options(parser)
    parser.add_argument("--router-balance", type=float, default=0.0)
    parser.add_argument("--router-z-loss", type=float, default=0.0)
    parser.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable multi-token prediction (one extra horizon by default, off for new runs)")
    parser.add_argument("--mtp-depth", type=int, default=0, help="Extra future token predictions")
    parser.add_argument("--mtp-weight", type=float, default=0.1)
    parser.add_argument("--mtp-block-attention", action="store_true",
                        help="Use bounded query blocks and recompute packed SDPA masks for --mtp-attention")
    fim_options(parser)
    parser.add_argument("--compile-graph-model", action="store_true",
                        help="Compile the Base model before explicit forward/backward CUDA Graph capture")
    parser.add_argument("--keep-python-gc", action="store_true",
                        help="Leave Python GC under the caller's control when hosting multiple Base runs in one process")
    parser.add_argument("--lr-decay", choices=("linear", "cosine", "sqrt"), default="linear")
    return parser


def sft_parser():
    parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model", allow_abbrev=False)
    parser.add_argument("--resume", action="store_true", help="Recover exactly one verified SFT run")
    parser.add_argument("--run-id", help="Select a specific SFT run when using --resume")
    parser.add_argument("--cuda-graph", choices=("on", "off"), default="on")
    parser.add_argument("--expert-parallel", action="store_true", help="Shard MoE experts across torchrun ranks")
    _add_common_options(parser)
    parser.add_argument("--train-profile-dir", help="optional SFT trace directory, one subdirectory per rank")
    parser.add_argument("--train-profile-steps", type=int, default=3, help="successful active updates after profiler warmup")
    parser.add_argument("--profile-compile", action="store_true", help="record per-update compilation time")
    parser.add_argument("--timing-warmup-steps", type=int, default=11,
                        help="successful updates excluded from steady timing after launch or resume")
    # Model loading
    parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
    parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
    parser.add_argument("--resume-step", type=int, default=None, help="resume an SFT checkpoint at this committed step")
    parser.add_argument("--init-model-tag", help="Parent checkpoint tag when a new SFT stage has its own --model-tag")
    parser.add_argument("--init-source", choices=("base", "cpt", "distill", "dpo", "rlvr", "sft"), default="base",
                        help="checkpoint family for a fresh SFT run")
    parser.add_argument("--save-every", type=int, default=0, help="save a resumable SFT checkpoint every N updates (0=end only)")
    parser.add_argument("--save-every-seconds", type=float, default=0.0,
                        help="also save after this many wall seconds since the last published checkpoint (0=off)")
    parser.add_argument("--gpu-budget-hours", type=float, default=None,
                        help="total Base and SFT campaign device-hours (inherits a Base checkpoint cap)")
    parser.add_argument("--budget-spent-gpu-hours", type=float, default=None,
                        help="prior campaign device-hours, required only for an external ledger override")
    parser.add_argument("--budget-reserve-seconds", type=float, default=300.0,
                        help="wall seconds reserved for a final resumable checkpoint")
    parser.add_argument("--budget-expected-step-seconds", type=float, default=60.0,
                        help="conservative initial wall-time bound for one SFT update")
    parser.add_argument("--load-optimizer", type=int, choices=(0, 1), default=1, help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)")
    # Training horizon
    parser.add_argument("--num-iterations", type=int, default=-1, help="number of optimization steps (-1 = full epoch)")
    parser.add_argument("--max-empty-windows-per-update", type=int, default=64,
                        help="maximum consecutive globally empty candidate windows")
    parser.add_argument("--isolate-conversations", type=int, choices=(0, 1), default=0,
                        help="isolate packed conversations in attention and smear (1=yes)")
    parser.add_argument("--conditional-embedding", action=argparse.BooleanOptionalAction, default=None,
                        help="Opt into compression embeddings for explicit first-turn instructions. "
                             "Requires isolated documents and a fresh optimizer when adding the table.")
    parser.add_argument("--reset-conversation-positions", type=int, choices=(0, 1), default=0,
                        help="reset packed conversation RoPE positions (requires --isolate-conversations=1)")
    # Batch sizes (default: inherit from pretrained checkpoint)
    parser.add_argument("--max-seq-len", type=int, default=None, help="max context length (default: inherit from pretrain)")
    parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain)")
    parser.add_argument("--total-batch-size", type=int, default=None, help="global tokens per update (default: one global microbatch, resume: saved batch)")
    # Optimization (default: inherit from pretrained checkpoint)
    parser.add_argument("--embedding-lr", type=lr_number, default=None,
                        help="embedding LR before width scaling, bypassing Base batch scaling (default: inherit Base group LR)")
    parser.add_argument("--unembedding-lr", type=lr_number, default=None,
                        help="unembedding LR before width scaling, bypassing Base batch scaling (default: inherit Base group LR)")
    parser.add_argument("--matrix-lr", type=lr_number, default=None,
                        help="matrix LR bypassing Base batch scaling (default: inherit Base group LR)")
    parser.add_argument("--adamw-weight-decay", type=float, default=None,
                        help="AdamW weight decay for fresh SFT (default: 0)")
    parser.add_argument("--sparse-lm-head-capacity", type=int, default=None,
                        help="maximum supervised positions per sparse microbatch (0 disables). "
                             "Use --loss-chunk-size to bound each projection after row selection.")
    parser.add_argument("--loss-mode", choices=("uniform", "token_weighted"),
                        help="SFT objective (fresh default: uniform; exact resume inherits the checkpoint)")
    parser.add_argument("--answer-loss-weight", type=float, help="weight of the final answer in token_weighted mode")
    parser.add_argument("--region-loss-weight", action="append", default=[], metavar="REGION=WEIGHT",
                        help="override one supervised region in token_weighted mode; may be repeated")
    parser.add_argument("--init-lr-frac", type=lr_number, default=0.8, help="initial LR as fraction of base LR")
    parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=lr_number, default=0.0, help="final LR as fraction of initial LR")
    # Evaluation
    parser.add_argument("--eval-every", type=int, default=200, help="evaluate val bpb every N steps (-1 = disable)")
    parser.add_argument("--eval-tokens", type=int, default=40*524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="stop after this many valid non-improving validations (0=disabled)")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0,
                        help="minimum validation BPB improvement")
    parser.add_argument("--min-val-examples", type=int, default=None,
                        help="minimum distinct validation examples eligible for early stopping")
    parser.add_argument("--min-val-targets", type=int, default=None,
                        help="minimum supervised validation targets eligible for early stopping")
    parser.add_argument("--min-val-task-examples", type=int, default=None,
                        help="minimum distinct examples of each validation task")
    parser.add_argument("--sft-test-tokens", type=int, default=0, help="evaluate final assistant BPB on local LCCC test tokens (0 = disable)")
    parser.add_argument("--sft-eval-chunk-size", type=int, default=0,
                        help="Project at most N supervised positions at once for validation/test (0 = dense)")
    parser.add_argument("--sft-eval-trim-padding", action=argparse.BooleanOptionalAction, default=None,
                        help="Trim empty rows and common trailing padding before eager dense validation/test")
    parser.add_argument("--sft-content-accuracy", action="store_true",
                        help="Report teacher-forced text token and span-initial accuracy on validation and test")
    parser.add_argument("--sft-task-diagnostics", action="store_true",
                        help="Report per-task teacher-forced losses, answer boundaries and supervision")
    parser.add_argument("--sft-short-answer-tokens", type=int, default=16,
                        help="Inclusive short answer threshold in task diagnostics")
    parser.add_argument("--chatcore-every", type=int, default=-1,
                        help="optional public-test ChatCORE diagnostic every N steps (-1 = disable)")
    parser.add_argument("--chatcore-max-cat", type=int, default=-1, help="max problems per categorical task for ChatCORE")
    parser.add_argument("--chatcore-max-sample", type=int, default=24, help="max problems per generative task for ChatCORE")
    add_training_generation(parser, "chatcore", 512, 50)
    # Data mixture
    parser.add_argument("--sft-dataset-path", help="Use local LCCC Parquet train/ and val/ shards with a turns column")
    parser.add_argument("--verifiable-task-dir", help="Use a generated, split-isolated JSONL task corpus")
    parser.add_argument("--reasoning-corpus", type=lambda path: str(Path(path).resolve()),
                        help="Use a compiled reasoning train/dev bundle; SFT never reads sealed test data")
    parser.add_argument("--sft-sampling-recipe", help="Frozen TaskMixture or standalone local-sft-v1 JSON")
    parser.add_argument("--reject-cross-split-duplicates", action="store_true",
                        help="require a local converted manifest and reject normalized exact duplicates across splits")
    parser.add_argument("--mmlu-epochs", type=int, default=3, help="number of epochs of MMLU in training mixture (teaches Multiple Choice)")
    parser.add_argument("--gsm8k-epochs", type=int, default=4, help="number of epochs of GSM8K in training mixture (teaches Math and Tool Use)")
    parser.add_argument("--sft-shuffle-seed", type=int, default=42, help="seed for reproducible fixed-step SFT epoch permutations")
    parser.add_argument("--sft-packing-policy", choices=("best_fit", "epoch_first", "fair"), default=None,
                        help="packing policy (new fixed-step runs default to epoch_first)")
    parser.add_argument("--max-sft-chars", type=int, default=100000, help="reject a conversation above this many source characters before tokenization")
    parser.add_argument("--verify-rl-holdout", action="store_true",
                        help="Check local SFT prompts against the GSM8K RL development partition")
    return parser
