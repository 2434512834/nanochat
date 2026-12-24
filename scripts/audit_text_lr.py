"""Print actual optimizer group peaks and update-grid statistics without allocating model weights."""
import json
import math
from contextlib import redirect_stdout
from copy import copy
import sys

from nanochat.training_config import base_batch_lr_scale, BASE_DEFAULT_DATA_RATIO
from nanochat.training_routes.decay import base_lr_multiplier, is_matrix_group, safe_matrix_decay
from scripts.model_scale import preview_model, build_model_meta, estimate
from scripts.training_cli import base_parser, phase_multiplier, sft_parser


def audit(plan):
    base, sft = (next(s for s in plan["stages"] if s["mode"] == name) for name in ("base", "sft"))
    args = base_parser().parse_args([*base["args"], f"--num-iterations={base['steps']}"])
    chat = sft_parser().parse_args(sft["args"])
    vocab = int(next(a.split("=")[1] for a in plan["stages"][0]["args"] if a.startswith("--vocab-size=")))
    report = estimate(args, vocab)
    model = preview_model(args, vocab, "bfloat16")
    ref_args = copy(args)
    ref_args.ffn_activation = model.config.ffn_activation
    ref_args.ffn_align = args.ffn_align or 128
    ref = build_model_meta(ref_args, 12, "mha", vocab, "bfloat16", aspect_ratio=args.aspect_ratio)
    def count(m):
        stats = m.num_scaling_params()
        return stats["lm_head"] + stats["transformer_matrices"]
    scale = base_batch_lr_scale(args.total_batch_size)
    ratio = args.target_param_data_ratio if args.target_param_data_ratio > 0 else BASE_DEFAULT_DATA_RATIO
    wd = args.weight_decay * scale * ratio * count(ref) / report["tokens"]
    opt = model.setup_optimizer(**{k: getattr(args, k) * scale for k in
                                  ("embedding_lr", "unembedding_lr", "scalar_lr", "matrix_lr")},
                                weight_decay=wd, muon_ns_steps=args.muon_ns_steps,
                                gdn_qkv_split=args.gdn_qkv_split, matrix_optimizer=args.matrix_optimizer)
    names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    grouped = [id(p) for g in opt.param_groups for p in g["params"]]
    assert set(grouped) == set(names) and len(grouped) == len(names)
    steps = base["steps"]
    curve = [phase_multiplier(args.lr_phases, i, steps) if args.lr_phases else
             base_lr_multiplier(i, steps, args.warmup_steps, args.warmdown_ratio, args.final_lr_frac, args.lr_decay)
             for i in range(steps)]
    effective = safe_matrix_decay(opt.param_groups, wd, args.weight_decay * scale, max(curve))
    report.update(scale=scale, scaling_params=count(model), d12=count(ref), groups=[], tensors=len(names),
                  multipliers=[curve[0], max(curve), curve[-1]], zero_steps=curve.count(0),
                  max_index=curve.index(max(curve)), wd=effective)
    for g in opt.param_groups:
        p = g["params"][0]
        lr = g["initial_lr"]
        shape_scale = math.sqrt(max(1., p.shape[0] / p.shape[1])) if g["kind"] == "muon" else 1.
        report["groups"].append(dict(name=names[id(p)], shape=list(p.shape), count=len(g["params"]),
                                     peak=lr, first=lr*curve[0], last=lr*curve[-1],
                                     sft_peak=lr*chat.init_lr_frac, shape_multiplier=shape_scale,
                                     decay=effective if is_matrix_group(g) else g["weight_decay"]))
    return report


if __name__ == "__main__":
    plan = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        result = audit(plan)
    print(json.dumps(result, indent=2))
