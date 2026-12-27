"""Compare explicit attention VJPs against archived, fixed packed FA2 probes."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.attention.fa2_train import packed_fa2


def vjp(tensors, offsets, saved, dtype, *, round_probability=False):
    parts = []
    for left, right in zip(offsets[:-1], offsets[1:], strict=True):
        q, k, v, dy = (t[:, left:right].transpose(1, 2).to(dtype) for t in tensors)
        scale = q.shape[-1] ** -0.5
        causal = torch.ones((right-left, right-left), device=q.device, dtype=torch.bool).tril()
        probability = ((q @ k.mT) * scale).masked_fill(~causal, -torch.inf).softmax(-1)
        out = probability @ v if saved is None else saved[:, left:right].transpose(1, 2).to(dtype)
        score_grad = probability * (dy @ v.mT - (dy * out).sum(-1, keepdim=True))
        value_probability = probability.bfloat16().to(dtype) if round_probability else probability
        parts.append(torch.stack((score_grad @ k * scale, score_grad.mT @ q * scale,
                                  value_probability.mT @ dy)).transpose(2, 3))
    return torch.cat(parts, dim=2).bfloat16().cpu()


def compare(actual, expected):
    actual, expected = actual.float(), expected.float()
    err = (actual - expected).abs()
    mask = ~torch.isclose(actual, expected, atol=.001, rtol=.05)
    return dict(max_absolute=float(err.max()),
                max_relative=float((err / expected.abs().clamp_min(1e-30)).max()),
                percentiles=torch.quantile(err.flatten(), torch.tensor([.5, .95, .99])).tolist(),
                sign_agreement=float((actual.sign() == expected.sign()).float().mean()),
                outside=int(mask.sum()), coordinates=mask.nonzero().tolist(),
                near_zero_outside=int((mask & (expected.abs() <= 1e-7)).sum()))


def run(source):
    data = torch.load(source, weights_only=True)
    inputs = [t.cuda() for t in data["inputs"]]
    offsets = data["offsets"]
    saved = packed_fa2(*inputs[:3], torch.tensor(offsets, dtype=torch.int32, device="cuda"),
                       (-1, -1), deterministic=True)
    math = data["gradients"]["math"][0]
    fa2 = data["gradients"]["deterministic"][0]
    arms = {
        "fa2": fa2,
        "fp64": vjp(inputs, offsets, None, torch.float64),
        "fp32_candidate": vjp(inputs, offsets, None, torch.float32),
        "saved_output_only": vjp(inputs, offsets, saved, torch.float64),
        "bf16_value_probability_only": vjp(inputs, offsets, None, torch.float64, round_probability=True),
    }
    result = {name: {key: [compare(a, b) for a, b in zip(gradients, ref, strict=True)]
                    for key, ref in (("math", math), ("fa2", fa2))}
              for name, gradients in arms.items()}
    return dict(offsets=offsets, gradient_order=["dq", "dk", "dv"], arms=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  layouts=[run(path) for path in sorted(args.source.glob("layout-*.pt"))])
    if len(result["layouts"]) != 3:
        raise ValueError("Expected all three original layouts")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False)


if __name__ == "__main__":
    main()
