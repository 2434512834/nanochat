"""CLI options shared by the training entry points."""

import argparse
import os
import sys
from pathlib import Path

from nanochat.attention.config import (
    ATTENTION_CHOICES, ATTENTION_STATUS, DSA_TRAIN_BACKENDS, DEFAULT_TRAIN_ATTENTION as DEFAULT_TRAIN_ATTENTION,
    GQA_KV_HEADS as GQA_KV_HEADS, VENDORS,
)
from nanochat.dataset import add_dataset_path_argument
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.model_config import FFN_ACTIVATIONS
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE, TRAINING_FLOPS_ESTIMATES
from nanochat.ffn import DEFAULT_FFN_EXPANSION, parse_expansion
from nanochat.training.batch import BASE_DEFAULT_DATA_RATIO
from nanochat.training import FP8_RECIPE
from nanochat.training_generation import add_training_generation
from nanochat.gpu_profiles.execution_mode import add_execution_mode
from nanochat.training_routes.architecture import architecture_options
from nanochat.training_routes.fim import fim_options
from nanochat.training_routes.decay import ADAMW_MATRIX_DECAY, ADAMW_MATRIX_LR, lr_number

FULL_SEQUENCE_BACKENDS = ("standard", "torch", "fla")

def validate_base_lr(args, steps, rates):
    """Validate the discrete updates, including peaks between two optimizer steps."""
    import math
    from nanochat.training_routes.lr_schedule import optimizer_lr_multiplier
    start = steps - round(args.warmdown_ratio * steps)
    indices = {0, steps - 1, start - 1, start, steps - 2, args.warmup_steps}
    scales = [optimizer_lr_multiplier(i, steps, args.warmup_steps, args.warmdown_ratio,
                                      args.final_lr_frac) for i in indices if 0 <= i < steps]
    from nanochat.training_routes.decay import check_stage_lr
    active = [x for x in scales if x != 0]
    rates = [r for r in rates if r != 0]
    if not rates or not active or not all(math.isfinite(x) and x > 0 for x in rates + active):
        raise ValueError("BASE needs a positive finite FP32 learning rate on at least one actual update")
    try:
        check_stage_lr(max(rates) * max(active), min(rates) * min(active))
    except ValueError as error:
        raise ValueError("BASE learning rate is unsafe on an actual update in an active group") from error


def cli_supplied(name, *, flags=None):
    option = "--" + name.replace("_", "-")
    if flags is None:
        flags = (arg.partition("=")[0] for arg in sys.argv[1:])
    return any(flag in (option, "--no-" + option[2:]) for flag in flags)


def add_fp32_matmul_options(parser):
    parser.add_argument("--strict-fp32", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fp32-matmul-mode", choices=("strict", "tf32"),
                        help="FP32 matrix compute: strict (default for FP32) or TF32 on supported CUDA")


def _add_common_options(parser):
    from nanochat.cpu_profiles.runtime import add_options
    from nanochat.gpu_profiles.cli import add_gpu_model

    add_gpu_model(parser)
    add_options(parser)
    parser.add_argument("--continual-config", help="Shared domain replay and regression policy JSON")
    parser.add_argument("--attention-config", type=Path,
                        help="JSON attention composition for a fresh run")
    add_attention_backend_argument(parser, training=True)
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    parser.add_argument("--device-type", choices=("", "cuda", "cpu", "mps"), default="",
                        help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--training-mode", choices=("auto", "single", "multi"), default="auto",
                        help="select direct single-device or torchrun multi-device runtime")
    parser.add_argument("--max-grad-norm", type=float, default=None,
                        help="optional global norm clipping threshold after gradient reduction (default: monitor only)")
    parser.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float32"),
                        default=os.getenv("NANOCHAT_TRAIN_DTYPE"),
                        help="Training precision (default: NANOCHAT_TRAIN_DTYPE or auto)")
    add_fp32_matmul_options(parser)


def add_ffn_options(parser):
    parser.add_argument("--ffn-activation", choices=FFN_ACTIVATIONS,
                        help="Fresh training activation (default: SwiGLU). Resumes use the saved architecture.")
    width = parser.add_mutually_exclusive_group()
    width.add_argument("--ffn-expansion", type=parse_expansion,
                       help=f"Positive ratio or fraction. Default {DEFAULT_FFN_EXPANSION} for all activations.")
    width.add_argument("--ffn-hidden-dim", type=int, help="Exact aligned hidden width")
    parser.add_argument("--ffn-align", type=int, help="FFN alignment multiple (default 128)")


def base_parser():
    from nanochat.gpu_profiles.cli import add_optimizations
    parser = argparse.ArgumentParser(description="Pretrain base model", allow_abbrev=False)
    parser.add_argument("--expert-parallel", action="store_true", help="Shard MoE experts across torchrun ranks")
    _add_common_options(parser)
    add_optimizations(parser)
    parser.add_argument("--fa2-deterministic", action=argparse.BooleanOptionalAction,
                        help="Require deterministic backward on full FA2")
    parser.add_argument("--full-sequence-backend", choices=FULL_SEQUENCE_BACKENDS,
                        help="Select standard or whole-sequence execution. Eligible fresh native BF16 "
                             "runs on one RTX 4060 default to torch. FLA is explicit and requires fla-core. "
                             "Resume inherits the checkpoint policy.")
    parser.add_argument("--dsa-backend", choices=DSA_TRAIN_BACKENDS,
                        help="DSA training: compact gather (default) or experimental indexed CUDA kernel")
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
                        help="BASE experiment only: freeze one enabled native coefficient at its neutral value")
    parser.add_argument("--data-shuffle-seed", type=int, default=None, help="Base train data shuffle seed (default: 42 for new runs; checkpoint value on resume)")
    parser.add_argument("--shuffle-buffer-size", type=int, help="Maximum documents per shuffle window (4096, 0 disables)")
    parser.add_argument("--shuffle-active-groups", type=int, help="Maximum row groups per window (4)")
    parser.add_argument("--shuffle-buffer-bytes", type=int, help="Estimated payload budget per window (256 MiB, minimum one raw batch)")
    parser.add_argument("--packing-buffer-size", type=int, default=None, help="Best-Fit document buffer size (default: 1000; checkpoint value on resume)")
    parser.add_argument("--packing-policy", choices=("obfd", "fifo_bestfit"),
                        help="BASE document packing (default: bounded OBFD; resume inherits checkpoint)")
    parser.add_argument("--tokenized-cache-dir", type=str,
                        help="Optional persistent cache for pre-packing training document tokens")
    parser.add_argument("--row-group-cache-mib", type=int, default=None,
                        help="experimental decoded Parquet text cache per rank in MiB (default: off, inherited on resume)")
    parser.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the CPU ring buffer (default on Linux CUDA)")
    parser.add_argument("--bad-sample-policy", choices=("error", "skip"), default=None,
                        help="how to handle invalid Parquet text/tokenizer rows (default: error; checkpoint value on resume)")
    parser.add_argument("--max-document-chars", type=int, default=None, help="optional character limit before tokenization")
    parser.add_argument("--max-document-tokens", type=int, default=None, help="optional encoded document length limit")
    parser.add_argument("--context-overlap", type=int, default=None,
                        help="Replay this many masked body tokens at each continuation (default 0)")
    parser.add_argument("--long-doc-fraction", type=float, default=None,
                        help="Soft row scheduling target for fresh body tokens from documents longer than T")
    parser.add_argument("--track-packed-refs", action=argparse.BooleanOptionalAction, default=None,
                        help="record physical document references and per-source supervised tokens in checkpoints")
    parser.add_argument("--exposure-audit-dir", type=str, default=None,
                        help="optional per-rank SQLite directory for exact successful-update sample exposure audit")
    parser.add_argument("--reject-cross-split-duplicates", action=argparse.BooleanOptionalAction, default=True,
                        help="scan BASE splits for duplicate text (default on); off still binds shard hashes")
    parser.add_argument("--data-isolation-report", help="Use an independently audited and sealed dataset")
    parser.add_argument("--strict-data-isolation", action="store_true", help="Require the independent isolation proof")
    parser.add_argument("--independent-documents", action=argparse.BooleanOptionalAction, default=None,
                        help="Protect independent documents packed in one row, with continuous RoPE positions")
    # FP8 training
    parser.add_argument("--fp8", action="store_true", help="enable FP8 training on a supported CUDA GPU")
    parser.set_defaults(fp8_recipe=FP8_RECIPE)
    # Model architecture
    parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
    parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
    parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
    parser.add_argument("--attention", choices=ATTENTION_CHOICES,
                        help=f"Default {DEFAULT_TRAIN_ATTENTION}, inherit on resume. "
                        + ", ".join(f"{key} [{ATTENTION_STATUS[key]}] {VENDORS.get(key, '')}".rstrip()
                                    for key in ATTENTION_CHOICES))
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
    parser.add_argument("--flops-estimate", choices=TRAINING_FLOPS_ESTIMATES, default=LEGACY_FLOPS_ESTIMATE,
                        help="Versioned BASE budget formula for complete sequence rows")
    parser.add_argument("--target-param-data-ratio", type=float, default=BASE_DEFAULT_DATA_RATIO, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
    # Optimization
    parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
    parser.add_argument("--total-batch-size", type=int, default=None, help="global tokens per update (default: one global microbatch, -1: opt into automatic scaling)")
    parser.add_argument("--embedding-lr", type=lr_number, default=0.3, help="learning rate for embedding parameters (Adam)")
    parser.add_argument("--unembedding-lr", type=lr_number, default=0.008, help="learning rate for unembedding parameters (Adam)")
    parser.add_argument("--weight-decay", type=float, default=0.28, help="scheduled weight decay for Transformer matrices")
    parser.add_argument("--matrix-lr", type=lr_number, default=0.02,
                        help="Muon learning rate for Transformer matrices before batch scaling")
    parser.add_argument("--matrix-optimizer", choices=("muon", "adamw"), default="muon",
                        help="Optimizer for Transformer matrices. Full AdamW is a single-rank BASE research baseline.")
    parser.add_argument("--adamw-matrix-lr", type=lr_number, default=ADAMW_MATRIX_LR,
                        help="Learning rate for AdamW Transformer matrices before batch scaling")
    parser.add_argument("--adamw-matrix-weight-decay", type=float, default=ADAMW_MATRIX_DECAY,
                        help="Constant decoupled weight decay for AdamW Transformer matrices")
    parser.add_argument("--muon-ns-steps", type=int, choices=(1, 2, 3, 4, 5, 8), default=5)
    parser.add_argument("--gdn-qkv-split", choices=("whole", "projection", "head"), default="whole",
                        help="GDN QKV Muon orthogonalization boundary")
    parser.add_argument("--scalar-lr", type=lr_number, default=0.5, help="learning rate for scalars and smear/backout parameters")
    parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=lr_number, default=0.05,
                        help="last update LR as fraction of peak when a multi-update warmdown is active")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
    parser.add_argument("--tokenizer-dir", help="Tokenizer directory for a fresh BASE run")
    parser.add_argument("--tokenizer-sha256", help="Expected SHA-256 for the selected or checkpoint-bound tokenizer")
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
    parser.add_argument("--save-every", type=int, default=-1,
                        help="save checkpoints every N steps (-1 disables step-based saves)")
    parser.add_argument("--save-every-seconds", type=float, default=900.0,
                        help="also save after this many wall seconds since the last published checkpoint (0=off)")
    # Output
    parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")

    architecture_options(parser)
    parser.add_argument("--router-balance", type=float, default=0.0)
    parser.add_argument("--router-z-loss", type=float, default=0.0)
    parser.add_argument("--mtp-depth", type=int, default=0,
                        help="Extra future token predictions from the dedicated decoder (0 disables MTP)")
    parser.add_argument("--mtp-weight", type=float, default=0.1)
    fim_options(parser)
    parser.add_argument("--compile-graph-model", action="store_true",
                        help="Compile the Base model before explicit forward/backward CUDA Graph capture")
    add_execution_mode(parser)
    parser.add_argument("--keep-python-gc", action="store_true",
                        help="Leave Python GC under the caller's control when hosting multiple Base runs in one process")
    parser.add_argument("--parallel-config", help="Explicit multi-rank BASE contract JSON")
    parser.add_argument("--finalize-at-epoch-cap", action="store_true", default=None,
                        help="Evaluate and finish normally at the configured packed-data epoch cap")
    parser.add_argument("--resume", action="store_true", help="Recover exactly one verified BASE run")
    parser.add_argument("--run-id", help="Select a specific BASE run when using --resume")
    return parser


def sft_parser():
    from nanochat.attention.fla_train import add_posttrain_backend_argument

    parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model", allow_abbrev=False)
    add_posttrain_backend_argument(parser)
    parser.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=None,
                        help="experimental FP8 GEMMs on single-GPU BF16 CUDA (off for new runs)")
    parser.add_argument("--resume", action="store_true", help="Recover exactly one verified SFT run")
    parser.add_argument("--run-id", help="Select a specific SFT run when using --resume")
    parser.add_argument("--cuda-graph", choices=("on", "off"), default="on")
    add_execution_mode(parser)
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
    parser.add_argument("--init-checkpoint-id", help="Require the parent checkpoint to have this ID")
    parser.add_argument("--diagnostic-init", action="store_true",
                        help="Use an unpublished parent at an explicit tag and step for diagnostics")
    parser.add_argument("--init-source", choices=("base", "cpt", "distill", "dpo", "rlvr", "sft"), default="base",
                        help="checkpoint family for a fresh SFT run")
    parser.add_argument("--save-every", type=int, default=0,
                        help="save a resumable SFT checkpoint every N updates (0 disables the update interval)")
    parser.add_argument("--save-every-seconds", type=float, default=900.0,
                        help="also save after this many wall seconds since the last published checkpoint (0=off)")
    parser.add_argument("--gpu-budget-hours", type=float, default=None,
                        help="total Base and SFT campaign device-hours (inherits a Base checkpoint cap)")
    parser.add_argument("--budget-spent-gpu-hours", type=float, default=None,
                        help="prior campaign device-hours, required only for an external ledger override")
    parser.add_argument("--budget-reserve-seconds", type=float, default=300.0,
                        help="wall seconds reserved for a final resumable checkpoint")
    parser.add_argument("--budget-expected-step-seconds", type=float, default=60.0,
                        help="conservative initial wall-time bound for one SFT update")
    parser.add_argument("--load-optimizer", type=int, choices=(0, 1), default=1,
                        help="Require compatible Base optimizer buffers for a fresh warm start (0=weights only)")
    # Training horizon
    parser.add_argument("--num-iterations", type=int, default=-1, help="number of optimization steps (-1 = full epoch)")
    parser.add_argument("--max-empty-windows-per-update", type=int, default=64,
                        help="maximum consecutive globally empty candidate windows")
    parser.add_argument("--isolate-conversations", type=int, choices=(0, 1), default=None,
                        help="Protect independent conversations packed in one row, with continuous RoPE positions")
    parser.add_argument("--conditional-embedding", action=argparse.BooleanOptionalAction, default=None,
                        help="Opt into compression embeddings for explicit first-turn instructions. "
                             "Requires a fresh optimizer when adding the table.")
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
                        help="maximum supervised positions per sparse microbatch (0 disables).")
    parser.add_argument("--loss-mode", choices=("uniform", "token_weighted"),
                        help="SFT objective (fresh default: uniform; exact resume inherits the checkpoint)")
    parser.add_argument("--region-loss-weight", action="append", default=[], metavar="REGION=WEIGHT",
                        help="override one supervised region in token_weighted mode; may be repeated")
    parser.add_argument("--warmup-steps", type=int, default=0, help="number of steps for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=lr_number, default=0.0,
                        help="last update LR as fraction of peak when a multi-update warmdown is active")
    parser.add_argument("--sft-lr-multiplier", type=lr_number, default=1.0,
                        help="scale all fresh SFT group peak learning rates")
    # Evaluation
    parser.add_argument("--eval-every", type=int, default=200,
                        help="evaluate val BPB every N updates (-1 disables periodic validation)")
    parser.add_argument("--eval-tokens", type=int, default=40*524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="stop after this many valid non-improving validations (0=disabled)")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0,
                        help="minimum validation BPB improvement")
    parser.add_argument("--min-val-examples", type=int, default=None,
                        help="minimum distinct examples for qualified validation (default: 128)")
    parser.add_argument("--min-val-targets", type=int, default=None,
                        help="minimum supervised targets for qualified validation (default: 4096)")
    parser.add_argument("--min-val-task-examples", type=int, default=None,
                        help="minimum distinct examples per validation task (default: 8)")
    parser.add_argument("--sft-test-tokens", type=int, default=0, help="evaluate final assistant BPB on local LCCC test tokens (0 = disable)")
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
    parser.add_argument("--tokenized-cache-dir", help="Optional directory for persistent rendered SFT examples")
    parser.add_argument("--reject-cross-split-duplicates", action="store_true",
                        help="require a local converted manifest and reject normalized exact duplicates across splits")
    parser.add_argument("--data-isolation-report", help="Require an independently audited local SFT dataset")
    parser.add_argument("--strict-data-isolation", action="store_true", help="Require complete data exposure ancestry")
    parser.add_argument("--mmlu-epochs", type=int, default=3, help="number of epochs of MMLU in training mixture (teaches Multiple Choice)")
    parser.add_argument("--gsm8k-epochs", type=int, default=4, help="number of epochs of GSM8K in training mixture (teaches Math and Tool Use)")
    parser.add_argument("--sft-shuffle-seed", type=int, default=42, help="seed for reproducible fixed-step SFT epoch permutations")
    parser.add_argument("--sft-packing-policy", choices=("bfd", "best_fit", "epoch_first"), default=None,
                        help="packing policy (new runs default to bounded best-fit decreasing)")
    parser.add_argument("--max-sft-chars", type=int, default=100000, help="reject a conversation above this many source characters before tokenization")
    parser.add_argument("--verify-rl-holdout", action="store_true",
                        help="Check local SFT prompts against the GSM8K RL development partition")
    return parser


def training_device(args, parser) -> str:
    from nanochat.common import autodetect_device_type

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    if device_type not in ("cuda", "cpu", "mps"):
        parser.error("--device-type must be cuda, cpu, or mps")
    return device_type


def training_attention(args, parser, device_type: str) -> str | None:
    """Validate the explicit preference before applying hardware defaults."""
    from nanochat.flash_attention import ATTENTION_BACKENDS

    requested = args.attention_backend or os.getenv("NANOCHAT_TRAIN_ATTENTION_BACKEND")
    if requested is not None and requested not in ATTENTION_BACKENDS:
        parser.error(f"attention backend must be one of {', '.join(ATTENTION_BACKENDS)}")
    if requested not in (None, "auto", "sdpa") and device_type != "cuda":
        parser.error(f"attention backend {requested} requires CUDA")
    return requested


def training_engine_for(args, parser, device_type: str, *, distributed_initialized: bool, cpu_distributed=False):
    import torch
    from nanochat.training.dispatcher import create_engine

    try:
        return create_engine(
            args.training_mode,
            environ=os.environ,
            device_type=device_type,
            cuda_device_count=torch.cuda.device_count() if device_type == "cuda" else None,
            distributed_initialized=distributed_initialized,
            cpu_distributed=cpu_distributed,
        )
    except ValueError as error:
        parser.error(str(error))
