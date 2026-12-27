"""Record packed FA2 and SDPA Math VJPs with fixed quantized inputs."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.attention.fa2_train import packed_fa2


def audit(starts, repeats, destination):
    rng = torch.Generator(device="cuda").manual_seed(241)
    shape = (1, starts[-1], 2, 64)
    operands = tuple(torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)
                     for _ in range(4))
    q, k, v = (tensor.requires_grad_() for tensor in operands[:3])
    dy = operands[-1]
    spans = list(zip(starts[:-1], starts[1:], strict=True))
    offsets = torch.tensor(starts, device="cuda", dtype=torch.int32)
    modes = {}
    for mode in ("math", "default", "deterministic"):
        samples = []
        for _ in range(repeats):
            if mode == "math":
                with sdpa_kernel(SDPBackend.MATH):
                    out = torch.cat([
                        F.scaled_dot_product_attention(
                            *(tensor[:, a:b].transpose(1, 2) for tensor in (q, k, v)),
                            is_causal=True,
                        ).transpose(1, 2) for a, b in spans
                    ], dim=1)
            else:
                out = packed_fa2(q, k, v, offsets, (-1, -1), deterministic=mode == "deterministic")
            samples.append(torch.stack(torch.autograd.grad(out, (q, k, v), dy)).cpu())
        modes[mode] = torch.stack(samples)
    reference = modes["math"][0].float()
    summaries = {}
    for name, values in modes.items():
        changed = (values != values[0]).any(dim=0)
        outside = (~torch.isclose(values.float(), reference, atol=.001, rtol=.05)).any(dim=0)
        summaries[name] = dict(
            repeated_changes=changed.flatten(1).sum(1).tolist(),
            outside_math=outside.flatten(1).sum(1).tolist(),
            dq_regions=[
                dict(sequence=i, start=left, end=min(left + 64, end), head=head,
                     changed=int(changed[0, 0, left:min(left + 64, end), head].sum()),
                     outside=int(outside[0, 0, left:min(left + 64, end), head].sum()))
                for i, (start, end) in enumerate(spans) for left in range(start, end, 64)
                for head in range(shape[2])
            ],
        )
    with destination.open("xb") as raw:
        torch.save(dict(inputs=[t.detach().cpu() for t in operands], offsets=starts,
                        strides=[t.stride() for t in operands], gradients=modes), raw)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    args.output.mkdir()
    torch.backends.cuda.matmul.allow_tf32 = False
    layouts = ((0, 512), (0, 65, 512), (0, 256, 512))
    result = {str(layout): audit(layout, args.repeats, args.output / f"layout-{i}.pt")
              for i, layout in enumerate(layouts)}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
