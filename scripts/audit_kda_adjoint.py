"""Compare FLA's first fused backward stage with FP64 adjoints on its own saved factors."""

import argparse
import json
from pathlib import Path
import torch
from scripts.audit_attention_consistency import errors


def run(path, chunk):
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd_dhu_dv

    s = torch.load(path, map_location="cuda", weights_only=True)
    torch.manual_seed(319)
    do = torch.randn_like(s["output"])
    do[:, :32] = 0
    dht = torch.randn_like(s["initial"]) * 0.01
    kwargs = dict(
        q=s["qg"],
        k=s["kg"],
        w=s["w"],
        Aqk=s["Aqk"],
        gk=s["g"],
        scale=s["qg"].size(-1) ** -0.5,
        h0=s["initial"],
        state_v_first=False,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_offsets=None,
        chunk_size=chunk,
        use_graph=False,
    )
    for mode, dy, ds in (("both", do, dht), ("output", do, dht * 0), ("state", do * 0, dht)):
        dh, dh0, du = chunk_kda_bwd_dhu_dv(**kwargs, do=dy, dht=ds)
        for round_state in (False, True):
            end = ds.double()
            refs = []
            for i in reversed(range(dh.shape[1])):
                sl = slice(i * chunk, (i + 1) * chunk)
                q, k, w, a, g = (s[n][:, sl].double().transpose(1, 2) for n in ("qg", "kg", "w", "Aqk", "g"))
                y = dy[:, sl].double().transpose(1, 2)
                a = a[..., : q.size(-2)].tril()
                dv = a.transpose(-1, -2) @ y + k @ end
                refs.append(
                    dict(
                        chunk_index=i,
                        dh=errors(end, dh[:, i], 0.001, 0.05),
                        du=errors(dv, du[:, sl].transpose(1, 2), 0.001, 0.05),
                    )
                )
                end = (
                    g[..., -1, :].exp2().unsqueeze(-1) * end
                    + kwargs["scale"] * (q.transpose(-1, -2) @ y)
                    - w.transpose(-1, -2) @ dv
                )
                if round_state and i:
                    end = end.to(dh.dtype).double()
            yield dict(
                chunk=chunk,
                mode=mode,
                round_state=round_state,
                dh_dtype=str(dh.dtype),
                du_dtype=str(du.dtype),
                initial=errors(end, dh0, 0.001, 0.05),
                blocks=refs,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    with (args.directory / "adjoint.jsonl").open("x") as f:
        for c in (32, 64):
            for row in run(args.directory / f"torch.bfloat16-{c}-saved.pt", c):
                print(json.dumps(row), file=f, flush=True)
