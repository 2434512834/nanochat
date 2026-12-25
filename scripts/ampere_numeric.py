"""Single-update numerical audit with a real packed LCCC batch, separate from timing."""

import hashlib

import torch

from nanochat.dataloader import (
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.gpu_profiles import detect, runtime
from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.tokenizer import RustBPETokenizer
from scripts.ampere_bench import command, write
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser


def measure(a, folder):
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    token = RustBPETokenizer.from_directory(a.tokenizer)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        token,
        a.batch,
        a.length,
        "train",
        device="cuda",
        data_dir=[str(a.data)],
        shuffle_seed=42,
        independent_documents=True,
        fim_rate=0.1,
    )
    try:
        x, y, _, docs = next(loader)
        x, y, docs = (t.clone() for t in (x, y, docs))
    finally:
        loader.close()
    count = int(y.ne(-1).sum())
    if not count or not (docs[:, 1:] != docs[:, :-1]).any():
        raise ValueError("Need supervised targets and document boundaries")
    result = {
        "valid": count,
        "batch_sha256": hashlib.sha256(
            b"".join(t.cpu().numpy().tobytes() for t in (x, y, docs))
        ).hexdigest(),
    }

    def run(case, dtype):
        torch.manual_seed(42)
        flags = command(a, a.depth, a.length, a.batch, case, 100)[4:]
        args = base_parser().parse_args(flags)
        model = preview_model(args, token.get_vocab_size(), dtype)
        if args.attention == "dsa":
            # Match BASE's normalized layer setting before forward and backward.
            for block in model.transformer.h:
                block.attn.full_sequence_backend = (
                    None if args.full_sequence_backend == "standard" else args.full_sequence_backend
                )
            if case == "dsa-full" and not model.transformer.h[0].attn.use_full_sequence(a.batch, a.length):
                raise ValueError("DSA shape exceeds the full-sequence limits")
        model.to_empty(device=device)
        model.init_weights()
        # Exercise Q/K and MLP gradients even on this first diagnostic step.
        for name, v in model.named_parameters():
            if name.endswith("c_proj.weight"):
                torch.nn.init.normal_(v, std=0.01)
        model.configure_attention_backend("cuda", a.backend)
        report = runtime.configure(model, args, device, False, detect.lookup(a.gpu))
        opt = model.setup_optimizer()
        for g in opt.param_groups:
            g["lr"] *= 0.01
        graph = GraphedTrainStep(model, {}) if report["graph"] else None
        with torch.no_grad():
            logits = model(x, document_ids=docs)
            modified = x.clone()
            modified[docs == 0] = 0
            other = model(modified, document_ids=docs)
            if (
                not (docs == 0).any()
                or not (docs != 0).any()
                or not torch.equal(logits[docs != 0], other[docs != 0])
            ):
                raise AssertionError(
                    "Document isolation failed or probe has no coverage"
                )
        before = [v.detach().clone() for v in model.parameters()]
        for _ in range(4 if graph else 1):
            model.zero_grad(set_to_none=True)
            if graph:
                loss = graph(x, y, count, docs) / count
            else:
                loss = model(x, y, document_ids=docs, loss_reduction="sum") / count
                loss.backward()
        grads = [v.grad.detach() for v in model.parameters() if v.requires_grad]
        opt.step()

        def vector(ts):
            z = torch.cat([t.detach().float().flatten() for t in ts])
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite tensor")
            return z.cpu()

        out = {
            "logits": vector([logits]),
            "loss": vector([loss]),
            "gradients": vector(grads),
            "delta": vector(
                [v - b for v, b in zip(model.parameters(), before, strict=True)]
            ),
            "weights": vector(model.parameters()),
            "initial": vector(before),
        }
        for kind in ("adamw", "muon"):
            out[kind] = vector(
                t
                for g in opt.param_groups
                if g["kind"] == kind
                for v in g["params"]
                for t in opt.state.get(v, {}).values()
                if isinstance(t, torch.Tensor)
            )
        if not out["gradients"].norm() or not out["delta"].norm():
            raise ValueError("Zero gradient or update")
        return out

    ref = run("baseline", "bfloat16")
    result["baseline_norms"] = {k: float(v.norm()) for k, v in ref.items()}
    # BF16 has ~0.8% unit spacing. Allow accumulated rounding in gradients and
    # momentum. FP32 comparisons describe precision drift, not bit identity.
    limits = {
        "initial": 0.0,
        "logits": 0.02,
        "loss": 0.001,
        "gradients": 0.04,
        "delta": 0.05,
        "weights": 0.001,
        "adamw": 0.04,
        "muon": 0.05,
    }
    result["relative_l2_limits"] = limits
    for label, case, dtype in (
        ("fp32", "baseline", "float32"),
        ("candidate", a.case, "bfloat16"),
    ):
        trial = run(case, dtype)
        result[label] = {
            k: {
                "norm": float(v.norm()),
                "bitwise": torch.equal(v, ref[k]),
                "relative_l2": float(
                    (v - ref[k]).norm() / ref[k].norm().clamp_min(1e-30)
                ),
            }
            for k, v in trial.items()
        }
        del trial
    result["passed"] = all(
        result["candidate"][k]["relative_l2"] <= v for k, v in limits.items()
    )
    write(folder / "numerical_validation.json", result)
    if not result["passed"]:
        raise RuntimeError("Numerical audit failed")
