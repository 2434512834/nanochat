"""Collect actual activations and reconstruct per-head attention on full-support keys only."""

from collections import defaultdict
import itertools
import math
from runner import load, torch, json, DEVICE, END, O, encode, mode, F

probes = [
    ("请复制", s, s)
    for s in ["123", "124", "ABC", "ABD", "苹果", "香蕉", "321", "你好"]
]
probes += [
    ("请反转", "123", "321"),
    ("请照抄", "123", "123"),
    ("原样复制：", "a0d", "a0d"),
    ("原样复制：", "b0k", "b0k"),
    ("原样复制：", "x7g", "x7g"),
    ("原样复制：", "x8g", "x8g"),
]


def geometry(xs):
    x = torch.stack(xs).cpu().double()
    d = x - x.mean(0)
    sigma = torch.linalg.svdvals(d)
    p = sigma.square() / sigma.square().sum().clamp_min(1e-22)
    cov_rank = math.exp(float(-(p * p.clamp_min(1e-30).log()).sum())) if p.sum() else 0

    def cosine(z):
        z = F.normalize(z)
        m = z @ z.T
        return [
            None if float(d.norm()) < 1e-10 and z.norm() == 0 else m[i, j].item()
            for i, j in itertools.combinations(range(len(z)), 2)
        ]

    return dict(
        raw=cosine(x),
        centered=cosine(d),
        distance=torch.pdist(x).tolist(),
        var=float(d.square().mean()),
        effective=cov_rank,
        mean_norm=float(x.mean(0).norm()),
    )


@torch.no_grad()
def inspect(name):
    m, t = load(name)
    m.eval()
    captures = defaultdict(list)
    records = []
    end = t.encode_special(END)
    for command, s, a in probes:
        ids = encode(t, (command + s, a))[2]
        user = t.encode(command + s)
        assert user == ids[2:-2]
        offset = len(t.encode(command))
        while user[:offset] != t.encode(command)[:offset]:
            offset -= 1
        first = 2 + offset
        last = len(ids) - 2
        assert first < last
        gold = t.encode(a)[0]
        token = torch.tensor([ids], device=DEVICE)

        def hook(key, incoming=False):
            def record(module, inputs, out):
                value = inputs[0] if incoming else out
                captures[key].append(value[0, -1].float().clone())
                captures[key + ".payload"].append(value[0, first:last].float().mean(0))

            return record

        trace = {}
        handles = [
            m.transformer.wte.register_forward_hook(hook("embedding")),
            m.lm_head.register_forward_hook(hook("norm", True)),
        ]

        def observe(layer, x, q, k, visible):
            assert (
                q.size(1) == k.size(1) == len(ids) <= layer.top_k
                and layer.score_gap is None
            )
            assert (
                visible
                == torch.ones(
                    len(ids), len(ids), device=DEVICE, dtype=torch.bool
                ).tril()
            ).all()
            iq = layer.index_q(x).view(1, len(ids), layer.index_heads, layer.index_dim)
            indices, scores = layer._select(
                iq, layer.index_k(k.mean(2)), layer.index_weight(x), visible
            )
            assert (
                sorted(indices[0, -1].tolist()) == list(range(len(ids)))
                and scores[0, -1].isfinite().all()
            )
            z = torch.einsum("hd,thd->ht", q[0, -1], k[0]) * layer.head_dim**-0.5
            p = z.softmax(-1)
            trace[layer.layer_idx] = {
                "per_head": p.tolist(),
                "payload": p[:, first:last].sum(-1).tolist(),
                "command": p[:, 2:first].sum(-1).tolist(),
                "bos": p[:, 0].tolist(),
                "controls": (p[:, 1] + p[:, -2:].sum(-1)).tolist(),
                "indices": indices[0, -1].tolist(),
            }

        for j, b in enumerate(m.transformer.h):
            b.attn.observer = observe
            for key, module, incoming in [
                ("attn_in", b.attn, True),
                ("attn_out", b.attn, False),
                ("ffn_in", b.mlp, True),
                ("ffn_out", b.mlp, False),
                ("residual", b, False),
            ]:
                handles.append(
                    module.register_forward_hook(hook(f"{j}.{key}", incoming))
                )
        logits = m(token)[0, -1].float()
        captures["logits"].append(logits.clone())
        for h in handles:
            h.remove()
        for b in m.transformer.h:
            b.attn.observer = None
        mode(m, "dense")
        dense = m(token)[0, -1].float()
        mode(m, "original")

        def mask(fn):
            def omit(iq, ik, weight, visible):
                visible = visible.clone()
                visible[..., last:, first:last] = False
                return fn(iq, ik, weight, visible)

            return omit

        for b in m.transformer.h:
            b.attn._select = mask(b.attn._select)
        blocked = m(token)[0, -1].float()
        for b in m.transformer.h:
            del b.attn._select

        def measure(z):
            p = z.softmax(-1)
            return dict(
                gold=gold,
                top=int(z.argmax()),
                rank=int((z > z[gold]).sum()) + 1,
                p_gold=float(p[gold]),
                p_end=float(p[end]),
                gap=float(z[end] - z[gold]),
            )

        records.append(
            dict(
                q=command + s,
                ids=ids,
                span=[first, last],
                trace=trace,
                normal=measure(logits),
                blocked=measure(blocked),
                mask_l2=float((logits - blocked).norm()),
                dense_max=float((dense - logits).abs().max()),
            )
        )
    pairs = list(itertools.combinations(range(len(probes)), 2))
    p = torch.stack(captures["logits"]).double().softmax(-1)

    def entropy(v):
        return -(v * v.log()).sum()

    js = [
        float(entropy((p[i] + p[j]) / 2) - (entropy(p[i]) + entropy(p[j])) / 2)
        for i, j in pairs
    ]
    return dict(
        pairs=pairs,
        js=js,
        records=records,
        geometry={k: geometry(v) for k, v in captures.items()},
    )


if __name__ == "__main__":
    res = {}
    for name in [
        "random",
        "base",
        "800",
        "3000",
        "positive8",
        "exact128",
        "wide_copy",
        "original128",
    ]:
        r = res[name] = inspect(name)
        print(
            name,
            r["geometry"]["norm"]["effective"],
            max(z["dense_max"] for z in r["records"]),
        )
        (O / "representation.json").write_text(
            json.dumps(res, ensure_ascii=False, allow_nan=False)
        )
