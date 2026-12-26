"""Parse optional stage policies for training and exact resume."""
import math
from pathlib import Path

from .fim import check_fim_rates, fim_options
from .recompute import memory_options


def preference_beta(text):
    """Preference losses use FP32. A subnormal scale may flush to zero on device."""
    import argparse
    import torch

    beta = float(text)
    bounds = torch.finfo(torch.float32)
    if not bounds.tiny <= beta <= bounds.max:
        raise argparse.ArgumentTypeError("beta must be positive, finite and normal in FP32")
    return beta


def parse_routes(parser, mode):
    parser.add_argument("--checkpoint-preflight", action="store_true",
                        help="Before training, write and read a temporary diagnostic stage checkpoint on every rank")
    parser.add_argument("--continual-config", type=Path)
    if mode == "cpt":
        parser.add_argument("--selection-manifest", type=Path,
                            help="Bind primary training rows to a select_cpt_data manifest and its score ledger")
        parser.add_argument("--cross-rank-experts", action="store_true")
        parser.add_argument("--mx-qat", action="store_true",
                            help="Enable MXFP4/MXFP8 quantization-aware FFN training on the source checkpoint")
        parser.add_argument("--audit-domain-supervision", action="store_true",
                            help="Record input and supervised token counts separately for each corpus")
        parser.add_argument("--extend-context-to", type=int)
        parser.add_argument("--corpus-context", nargs=3, action="append", default=[],
                            metavar=("SPLIT", "TOKENS", "OVERLAP"),
                            help="Set a token window and masked overlap per train, validation, replay or task split")
        parser.add_argument("--extension-rope", choices=("auto", "linear", "ntk", "native", "yarn"), default="auto")
        fim_options(parser)
        parser.add_argument("--reject-overlap-tokens", type=int, default=0)
    if mode in ("distill", "cpt", "dpo", "rlvr"):
        parser.add_argument("--expert-parallel", action="store_true",
                            help="Shard routed experts and optimizer states across torchrun ranks")
    if mode in ("distill", "cpt"):
        parser.add_argument("--extra-teacher", nargs=3, action="append", default=[],
                            metavar=("DIR", "STEP", "WEIGHT"))
        parser.add_argument("--kd-loss", choices=("forward", "reverse", "topk"),
                            default="forward" if mode == "cpt" else None)
        parser.add_argument("--teacher-top-k", type=int, default=32)
        parser.add_argument("--kd-active-only", action="store_true",
                            help="Project teacher and student vocabulary only on supervised positions")
        parser.add_argument("--kd-chunk-size", type=int, default=0,
                            help="Block KD projections by supervised tokens or shared byte boundaries (0 disables)")
    if mode in ("distill", "dpo"):
        parser.add_argument("--online-max-tokens", type=int, default=256,
                            help="Maximum generated tokens per attempt including the stop token")
        parser.add_argument("--online-attempts", type=int, default=4,
                            help="Attempt cap per KD candidate or DPO pair")
    if mode == "distill":
        parser.add_argument("--response-active-only", action="store_true",
                            help="Project supervised text-teacher rows only, optionally in --loss-chunk-size blocks")
        parser.add_argument("--student-candidates", type=int, default=1)
        parser.add_argument("--on-policy-fraction", type=float)
        parser.add_argument("--self-distill", choices=("sdpo", "sdft"),
                            help="Condition a frozen source copy on feedback or a demonstration")
        parser.add_argument("--teacher-route", nargs=2, action="append", metavar=("TASK", "INDEX"),
                            help="Select teachers by row task; 0 is primary, 1..N are --extra-teacher entries")
        parser.add_argument("--cross-tokenizer", action="store_true",
                            help="Offline KL on the next byte at shared response boundaries")
    if mode == "dpo":
        parser.add_argument("--batch-preference-pairs", action="store_true",
                            help="Batch the two offline dense responses and project only supervised positions")
        parser.add_argument("--reference-cache-size", type=int, default=0,
                            help="Maximum frozen DPO/IPO completion scores kept per rank (offline only, 0 disables)")
        parser.add_argument("--flat-completion-ce", action="store_true",
                            help="Score preference tokens with 2D cross entropy (changes floating-point reduction order)")
        parser.add_argument("--skip-prompt-logits", action="store_true",
                            help="Project the vocabulary only from the first supervised position")
        parser.add_argument("--online-reward", type=Path)
        parser.add_argument("--preference", choices=("dpo", "ipo", "simpo", "kto", "orpo"), default="dpo")
        parser.add_argument("--simpo-margin", type=float, default=0.5)
    if mode == "rlvr":
        parser.add_argument("--rlvr-active-only", action="store_true",
                            help="Keep full context but project the vocabulary only for sampled actions")
    parser.add_argument("--retention-every", type=int, default=0)
    parser.add_argument("--max-retention-drop", type=float, default=.05)
    parser.add_argument("--max-loss-drift", type=float, default=.1)
    memory_options(parser)
    parser.add_argument("--example-storage", choices=("memory", "disk"), default="memory")
    parser.add_argument("--ffn-sharding", choices=("tp","ep"), help="Split FFNs across visible CUDA devices")
    parser.add_argument("--parallel", choices=("single", "data"), default="single")
    parser.add_argument("--optimizer", choices=("adamw", "cpu-adamw"), default="adamw")
    parser.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--data-guard", choices=("off", "reject", "dedup"), default="off")
    parser.add_argument("--sampler", choices=("uniform", "length", "hard", "fair"), default="uniform")
    parser.add_argument("--initial-fraction", type=float, default=0.25)
    parser.add_argument("--hard-candidates", type=int, default=4)
    parser.add_argument("--lr-decay", choices=("linear", "cosine", "sqrt"), default="linear")
    args = parser.parse_args()
    if mode == "distill":
        from .conditional_kd import configure
        configure(args, parser)
    if mode in ("distill", "dpo"):
        enabled = args.on_policy_fraction if mode == "distill" else args.online_reward
        if not enabled and (args.online_max_tokens != 256 or args.online_attempts != 4):
            parser.error("Online sampling limits require on-policy distillation or online DPO")
        if args.online_max_tokens < 2 or args.online_attempts < (2 if mode == "dpo" else 1):
            parser.error("Insufficient online generation or attempt budget")
    if (args.retention_every < 0 or not 0 <= args.max_retention_drop <= 1
            or not 0 <= args.max_loss_drift < math.inf):
        parser.error("Invalid retention limits")
    if not 0 < args.initial_fraction <= 1 or args.hard_candidates < 1:
        parser.error("Invalid sampler parameters")
    if mode == "cpt":
        if args.reject_overlap_tokens < 0 or args.reject_overlap_tokens == 1:
            parser.error("reject-overlap-tokens must be zero or at least two")
        try:
            check_fim_rates(args.fim_rate, args.fim_spm_rate)
        except ValueError as error:
            parser.error(str(error))
        if args.extend_context_to is None and args.extension_rope != "auto":
            parser.error("extension-rope requires --extend-context-to")
        if args.extend_context_to is not None and args.max_seq_len not in (None, args.extend_context_to):
            parser.error("max-seq-len must match the extension target")
    if mode in ("distill", "cpt") and (args.extra_teacher or args.kd_loss != "forward" or args.kd_active_only) and not args.teacher_dir:
        parser.error("Selected KD objective requires --teacher-dir")
    if mode in ("distill", "cpt") and args.kd_chunk_size and (
            args.kd_chunk_size < 0 or not args.kd_active_only):
        parser.error("--kd-chunk-size requires a nonnegative size and supervised positions (--kd-active-only)")
    if mode == "distill" and args.response_active_only and (args.teacher_dir or args.cuda_graph != "off"):
        parser.error("--response-active-only requires text targets and --cuda-graph=off")
    if mode == "distill" and args.on_policy_fraction and (
            not 0 < args.on_policy_fraction <= 1 or not args.teacher_dir or args.soft_weight != 1
            or args.parallel != "single"):
        parser.error("On-policy KD needs a fraction in (0,1], single device, teacher and --soft-weight 1")
    if mode == "dpo" and args.online_reward and (
            args.preference != "dpo" or args.parallel != "single" or args.sampler == "hard"):
        parser.error("Online ranking requires single-device DPO without hard sampling")
    if mode == "dpo" and (not math.isfinite(args.simpo_margin) or args.simpo_margin < 0):
        parser.error("Invalid SimPO margin")
    if mode == "dpo" and args.batch_preference_pairs and (
            args.preference == "kto" or args.online_reward or args.expert_parallel or args.reference_cache_size):
        parser.error("--batch-preference-pairs requires offline pairs without EP or single-response caching")
    if mode == "dpo" and args.reference_cache_size:
        if (args.reference_cache_size < 0 or args.preference not in ("dpo", "ipo")
                or args.online_reward or args.expert_parallel):
            parser.error("--reference-cache-size requires a nonnegative capacity and offline DPO/IPO without EP")
    if args.loss_chunk_size < 0:
        parser.error("--loss-chunk-size must be nonnegative")
    if args.loss_chunk_size and getattr(args, "teacher_dir", None):
        parser.error("Use --kd-chunk-size instead of --loss-chunk-size with a distillation teacher")
    return args


def rollout_resume_settings(current, saved):
    """Compare against the writer's depth only for equivalent RNG streams."""
    depth = saved.get("prefetch_groups", 0)
    if type(depth) is not int or depth < 0:
        raise ValueError("Invalid saved rollout prefetch depth")
    if depth and "prefetch_rng_version" not in saved:
        if current.get("prefetch_groups") != depth:
            raise ValueError("Legacy rollout RNG requires the original prefetch depth")
        return current
    if "prefetch_rng_version" in saved and (
            not depth or type(saved["prefetch_rng_version"]) is not int or saved["prefetch_rng_version"] != 2):
        raise ValueError("Unsupported rollout prefetch RNG version")
    expected = current.copy()
    expected.pop("prefetch_groups", None)
    expected.pop("prefetch_rng_version", None)
    if depth:
        expected.update(prefetch_groups=depth, prefetch_rng_version=2)
    return expected


def stage_settings(args):
    settings = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("save_every", "save_every_seconds", "resume", "run_id", "resume_step",
                       "gpu_budget_hours", "checkpoint_preflight")
        and not key.startswith("budget_")
    }
    # Extra teachers are bound by resolved checkpoint identities and numeric weights.
    settings.pop("extra_teacher", None)
    if settings.get("selection_manifest") is None:
        settings.pop("selection_manifest", None)
    for key in ("self_distill", "teacher_route", "cross_tokenizer"):
        if not settings.get(key):
            settings.pop(key, None)
    if not settings.get("kd_active_only"):
        settings.pop("kd_active_only", None)
    if settings.get("kd_chunk_size") == 0:
        settings.pop("kd_chunk_size")
    if not settings.get("response_active_only"):
        settings.pop("response_active_only", None)
    if not settings.get("continual_config"):
        settings.pop("continual_config", None)
    if not settings.get("retention_every"):
        for key in ("retention_every", "max_retention_drop", "max_loss_drift"):
            settings.pop(key, None)
    if settings.get("student_candidates") == 1:
        settings.pop("student_candidates")
    if not settings.get("expert_parallel"):
        settings.pop("expert_parallel", None)
    if not settings.get("cross_rank_experts"):
        settings.pop("cross_rank_experts", None)
    if not settings.get("adaptive_tasks"):
        settings.pop("adaptive_tasks", None)
    if not settings.get("corpus_context"):
        settings.pop("corpus_context", None)
    if hasattr(args, "kl_coef"):
        from .policy import DEFAULTS
        for key, default in DEFAULTS.items():
            if settings.get(key, default) == default:
                settings.pop(key, None)
    if not settings.get("ffn_sharding"):
        settings.pop("ffn_sharding", None)
    if not settings.get("require_agent_steps"):
        settings.pop("require_agent_steps", None)
    if settings.get("rollout_workers") == 1:
        settings.pop("rollout_workers")
    if settings.get("prefetch_groups") == 0:
        settings.pop("prefetch_groups")
    if settings.get("example_storage") == "memory":
        settings.pop("example_storage")
    for key, default in {"online_max_tokens": 256, "online_attempts": 4,
                         "attention_backend": None, "recompute": "off", "loss_chunk_size": 0, "preference": "dpo",
                         "optimizer": "adamw", "compute_dtype": "float32", "skip_prompt_logits": False,
                         "flat_completion_ce": False, "reference_cache_size": 0, "rlvr_active_only": False,
                         "batch_preference_pairs": False,
                         "parallel": "single", "data_guard": "off", "sampler": "uniform", "initial_fraction": 0.25,
                         "hard_candidates": 4, "lr_decay": "linear",
                         "on_policy_fraction": 0., "online_reward": None, "simpo_margin": 0.5, "kd_loss": "forward", "teacher_top_k": 32}.items():
        if key in settings and settings[key] == default:
            settings.pop(key)
    if hasattr(args, "fim_rate"):
        if not settings.get("fim_spm_rate"):
            settings.pop("fim_spm_rate", None)
        for key, default in {"extend_context_to": None, "extension_rope": "auto", "fim_rate": 0.0,
                             "reject_overlap_tokens": 0, "audit_domain_supervision": False, "mx_qat": False,
                             "teacher_dir": None, "teacher_step": None, "temperature": 2.0,
                             "soft_weight": 0.5}.items():
            if settings[key] == default:
                settings.pop(key)
    return settings
