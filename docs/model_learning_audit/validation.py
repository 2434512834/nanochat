"""Historic cosine, real optimizer deltas, and checkpoint round trips."""

from runner import (
    O,
    B,
    load,
    assess,
    examples,
    encode,
    padded,
    DEVICE,
    F,
    torch,
    stats,
    params_before,
    json,
    build_model,
    resolve_precision_policy,
    splits,
)
from nanochat.training_routes.decay import base_lr_multiplier
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.model_config import bind_model_config
from transfer import mixed, make
from pipeline import trace


def batches(tok):
    rows = [encode(tok, p) for p in examples("copy", 8)]
    x = padded([r[0] for r in rows], tok.get_bos_token_id())
    y = padded([r[1] for r in rows], -100)
    return x, y, torch.tensor([len(r[2]) - 1 for r in rows], device=DEVICE)


def optimizer_check():
    r = json.loads((B / "meta_000020.json").read_text())
    scale = r["base_lr_scale"]
    u = r["user_config"]
    c = r["training_schedule"]
    fs = [
        base_lr_multiplier(
            i,
            20,
            c["warmup_steps"],
            c["warmdown_ratio"],
            c["final_lr_frac"],
            u.get("lr_decay", "linear"),
        )
        for i in range(20)
    ]
    out = dict(
        batch=c["total_batch_size"],
        scale=scale,
        initial=r["optimizer_group_initial_lrs"],
        factors=fs,
        params={k: v for k, v in u.items() if k.endswith("_lr")},
    )
    m, t = load()
    x, y, pos = batches(t)
    opt = m.setup_optimizer(
        **{
            k: scale * u[k]
            for k in ("matrix_lr", "embedding_lr", "unembedding_lr", "scalar_lr")
        }
    )
    out["actual"] = [g["lr"] for g in opt.param_groups]
    for group in opt.param_groups:
        group["lr"] *= fs[0]
    opt.zero_grad(set_to_none=True)
    loss = m(x, targets=y.masked_fill(y == -100, -1))
    loss.backward()
    before = params_before(m)
    opt.step()
    out["muon"] = stats(
        m, before, {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    )
    out["embedding"] = {}
    for dtype in (torch.float32, torch.bfloat16):
        m, t = load()
        m.transformer.wte.to(dtype)
        p = m.transformer.wte.weight
        before = p.detach().clone()
        opt = torch.optim.AdamW([p], lr=1e-6)
        m(x, targets=y.masked_fill(y == -100, -1)).backward()
        opt.step()
        active = p.grad != 0
        out["embedding"][str(dtype)] = dict(
            nonzero=int(active.sum()), changed=int((active & (p != before)).sum())
        )
    return out


@torch.no_grad()
def cosine(name):
    m, t = load(name)
    x, y, pos = batches(t)
    v = m(x, logits_mode="hidden")[torch.arange(8), pos].float()
    u = F.normalize(v, dim=-1)
    return dict(
        cos=float((u @ u.T).triu(1).sum() / 28),
        top=m._project_logits(v).argmax(-1).tolist(),
    )


def export(name, step):
    m, t = load(name)
    where = O / "checkpoints" / name
    if not (where / f"meta_{step:06d}.json").exists():
        save_checkpoint(
            where,
            step,
            m.state_dict(),
            None,
            {
                **bind_model_config(m.config),
                "experiment": name,
                "purpose": "diagnostic-only",
                "step": step,
            },
            tokenizer=t,
        )
    v, t, _ = build_model(
        where,
        step,
        DEVICE,
        "eval",
        attention_backend="sdpa",
        precision_policy=resolve_precision_policy(DEVICE, "float32"),
    )
    assert all(torch.equal(p, v.state_dict()[k]) for k, p in m.state_dict().items())
    data = mixed(t) if name == "mixed" else make("copy")(t)
    return {k: assess(v, t, rows) for k, rows in data.items() if k != "train"}


if __name__ == "__main__":
    co = {
        k: cosine(k)
        for k in [
            "random",
            "base",
            "800",
            "3000",
            "original8",
            "positive8",
            "exact128",
            "wide_copy",
            "mixed",
        ]
    }
    print(co)
    (O / "cosine.json").write_text(json.dumps(co))
    fair = {}
    for step in (160, 320):
        m, t, meta = build_model(
            O.parent / "fair",
            step,
            DEVICE,
            "eval",
            attention_backend="sdpa",
            precision_policy=resolve_precision_policy(DEVICE, "float32"),
        )
        fair[str(step)] = {
            k: assess(m, t, rows) for k, rows in splits(t, "copy", 128).items()
        }
        print(step, fair[str(step)]["train"]["correct"])
    (O / "fair.json").write_text(json.dumps(fair, ensure_ascii=False))
    (O / "fair_pipeline.json").write_text(
        json.dumps(trace("fair", 320, "原样复制：a0d", "a0d"), ensure_ascii=False)
    )
    (O / "optimizer.json").write_text(json.dumps(optimizer_check()))
    for name, step in [("mixed", 1200), ("wide_copy", 640)]:
        (O / (name + "_reload.json")).write_text(
            json.dumps(export(name, step), ensure_ascii=False)
        )
