"""CPU-only, shape-based capacity estimates. No training, checkpoint or device allocation."""
import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys


# Nominal GQA-4 bins, represented by depth, aspect ratio and head dimension.
# Other variants keep this geometry. Their total parameter counts will differ.
SCALES = {
    "100M": (8, 96, 64), "300M": (21, 48, 64), "500M": (16, 96, 64),
    "1B": (20, 102, 128), "3B": (29, 105, 128), "7B": (39, 105, 128),
    "14B": (51, 100, 128), "32B": (70, 95, 128), "70B": (102, 80, 128),
    "100B+": (94, 108, 128), "200B": (120, 106, 128), "D32": (32, 64, 128),
}
VARIANTS = ("gqa", "dsa", "moe")


def _build(scale, variant, options, parser):
    from nanochat.model_config import bind_model_config
    from scripts.model_scale import preview_model
    depth, aspect, head = SCALES[scale]
    flags = [f"--depth={depth}", f"--aspect-ratio={aspect}", f"--head-dim={head}",
             f"--max-seq-len={options.context}", f"--device-batch-size={options.microbatch}",
             f"--total-batch-size={options.batch_tokens}", "--ffn-activation=swiglu", "--ffn-align=128",
             "--compute-dtype=bfloat16", "--embedding-precision=C", "--window-pattern=L", "--mtp-depth=0"]
    if scale == "D32":
        contract = Path(__file__).resolve().parents[1] / "configs/training/d32_preflight.json"
        flags.append(f"--ffn-hidden-dim={json.loads(contract.read_bytes())['ffn']}")
    if variant == "dsa":
        flags.extend(["--attention=dsa", "--dsa-top-k=128", "--dsa-score-gap=4"])
    else:
        flags.append("--attention=gqa-4")
    if variant == "moe":
        flags.extend(["--moe", "--experts=8", "--expert-top-k=2"])
    model = preview_model(parser.parse_args(flags), options.vocab_size, "bfloat16")
    if not all(p.is_meta for p in model.parameters()):
        raise RuntimeError("Expected a meta-only architecture")
    return model, flags, bind_model_config(model.config)["model_config_sha256"]


def _measure(scale, variant, options, parser, local_tokens, tokens):
    model, flags, config_id = _build(scale, variant, options, parser)
    c = model.config
    stats = model.num_scaling_params()
    total = stats["total"]
    # The whole expert bank is resident. Only top-k experts run per token.
    routed = sum(p.numel() for block in model.transformer.h if hasattr(block.mlp, "experts")
                 for p in block.mlp.experts.parameters())
    active = routed // c.experts * c.expert_top_k if c.experts else 0
    matmul = model.num_matmul_params()
    flops = model.estimate_flops(sequence_len=options.context)
    # Unsharded native optimizer proxy, FP32 trainable weights and states.
    # Each whole Muon matrix gets full momentum and one factored variance vector.
    matrices = stats["transformer_matrices"]
    variance = sum(max(p.shape) for p in model.transformer.h.parameters() if p.ndim == 2)
    optimizer = 4 * (matrices + variance) + 8 * (total - matrices)
    activations = 2 * local_tokens * c.n_layer * (4*c.n_embd + 2*c.ffn_hidden_dim*max(1, c.expert_top_k))
    scores = 4 * local_tokens * c.n_head * options.context
    gather = 4 * local_tokens * min(c.dsa_top_k or 0, options.context) * c.n_embd
    weights = gradients = 4 * total
    size = options.replicas
    # Ring all-reduce, sent bytes only. Zero on one GPU.
    communication = math.ceil(2 * gradients * (size-1) / size)
    checkpoint = weights + optimizer
    estimated_seconds = None
    if options.assumed_tflops is not None:
        estimated_seconds = (tokens * flops / 1e12) / options.assumed_tflops
        if not math.isfinite(estimated_seconds) or estimated_seconds <= 0:
            raise ValueError("Estimated runtime outside finite representable range")
    return dict(
        scale=scale, variant=variant, architecture_flags=flags, model_config_sha256=config_id,
        depth=c.n_layer, width=c.n_embd, heads=c.n_head, kv_heads=c.n_kv_head, ffn_width=c.ffn_hidden_dim,
        experts=c.experts, active_experts=c.expert_top_k if c.experts else 0,
        total_params=total, embedding_params=stats["wte"], lm_head_params=stats["lm_head"],
        non_embedding_params=total-stats["wte"], routed_params=routed, active_routed_params=active,
        active_params_per_token=total-routed+active, active_matmul_params=matmul,
        estimated_flops_per_token=flops, estimated_training_flops=flops*tokens,
        estimated_seconds=estimated_seconds,
        estimated_bytes=dict(
            weights=weights, gradients=gradients, optimizer_state=optimizer,
            persistent_training=weights+gradients+optimizer,
            activations_proxy=activations, attention_dense_scores_proxy=scores,
            attention_unblocked_dsa_kv_proxy=gather,
            allreduce_sent_per_rank_per_step=communication,
            checkpoint_payload=checkpoint, old_plus_new_checkpoint_payload=2*checkpoint,
        ),
    )


def report(options):
    from nanochat.training_config import accumulation_plan
    from scripts.training_cli import base_parser
    local, _, accumulation = accumulation_plan(
        options.batch_tokens, options.microbatch, options.context, options.replicas)
    tokens = options.tokens if options.tokens is not None else options.batch_tokens
    if tokens <= 0 or tokens % options.batch_tokens:
        raise ValueError("Token budget requires complete positive update batches")
    if options.vocab_size <= 0:
        raise ValueError("Vocabulary size must be positive")
    rate = options.assumed_tflops
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        raise ValueError("Assumed aggregate sustained TFLOPs/s must be finite and positive")
    parser = base_parser()
    rows = [_measure(scale, variant, options, parser, local, tokens)
            for scale in (options.scale or SCALES) for variant in (options.variant or VARIANTS)]
    return dict(
        method="cpu-meta", training_executed=False, gpu_measured=False, rows=rows,
        context=options.context, vocab_size=options.vocab_size, microbatch=options.microbatch,
        global_batch_tokens=options.batch_tokens, accumulation_steps=accumulation,
        hypothetical_data_replicas=options.replicas, steps=tokens//options.batch_tokens, tokens=tokens,
        assumed_aggregate_sustained_tflops=rate,
        assumptions=[
            "Scale labels denote reference GQA geometry. Use total_params for each actual variant.",
            "Active count includes embedding tables and excludes unselected experts. Matmul count excludes lookups.",
            "Training FLOPs use ModelStats full windows, not actual sparse kernel work or optimizer FLOPs.",
            "Unsharded FP32 weights/gradients and Muon+AdamW tensor states, BF16 activation proxies.",
            "Activations model four hidden and two gated FFN values per layer per selected expert.",
            "Dense FP32 scores and unblocked BF16 DSA K/V are separate single-layer proxies, not a peak.",
            "Dense-gradient ring all-reduce once per update. No expert parallel, sharding or latency model.",
            "Checkpoint payload excludes metadata, buffers and serialization overhead. Old plus new assumes rename.",
            "Time excludes data, optimizer, communication, evaluation, save and recovery overhead.",
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scale", action="append", choices=SCALES)
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--batch-tokens", type=int, default=262144)
    parser.add_argument("--tokens", type=int, help="Whole updates, defaults to one global batch")
    parser.add_argument("--replicas", type=int, default=1, help="Hypothetical data-parallel replicas for arithmetic only")
    parser.add_argument("--assumed-tflops", type=float, help="Explicit aggregate sustained training TFLOPs/s")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)
    try:
        # Model construction may print vocabulary alignment messages.
        with redirect_stdout(sys.stderr):
            result = report(options)
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if options.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print("Meta-only estimates, no training. Use --json for assumptions and full results.")
        print("Reference  Variant   Total params   Active params  Persistent GiB  Save GiB")
        for row in result["rows"]:
            sizes = row["estimated_bytes"]
            print(f"{row['scale']:>9} {row['variant']:>8} {row['total_params']:>14,d} "
                  f"{row['active_params_per_token']:>15,d} {sizes['persistent_training']/2**30:>15.2f} "
                  f"{sizes['checkpoint_payload']/2**30:>9.2f}")


if __name__ == "__main__":
    main()
