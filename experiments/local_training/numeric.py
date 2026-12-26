"""Full-vector checks outside the timing window, using real MuonAdamW steps."""
import io
import json
from dataclasses import replace

import torch

from nanochat.gpt import GPT

from .operators import relative
from .train import batch, build, configuration, parser


def snapshot(model, opt):
    params, grads, index = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            raise RuntimeError(f"missing gradient: {name}")
        params.append(p.detach())
        grads.append(p.grad)
        if ".index_" in name:
            index.append(p.grad)
    state = [x for group in opt.state.values() for x in group.values() if torch.is_tensor(x)]
    vectors = {}
    for key, seq in (("parameters", params), ("gradient", grads), ("index", index), ("state", state)):
        flat = torch.cat([x.detach().reshape(-1).float() for x in seq])
        if not flat.isfinite().all() or not flat.count_nonzero():
            raise ArithmeticError(f"bad {key}")
        vectors[key] = flat
    return vectors


def save_load(model, opt, a, mode):
    buf = io.BytesIO()
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.save((model.state_dict(), opt.state_dict(), rng), buf)
    buf.seek(0)
    weights, optimizer, rng = torch.load(buf, weights_only=True)
    fresh, other = build(a, mode, 9)
    fresh.load_state_dict(weights, strict=True)
    other.load_state_dict(optimizer)
    for key, value in fresh.state_dict().items():
        assert torch.equal(value, weights[key])
    restored = other.state_dict()
    assert restored["state"].keys() == optimizer["state"].keys()
    for key, state in restored["state"].items():
        assert state.keys() == optimizer["state"][key].keys()
        for field, value in state.items():
            target = optimizer["state"][key][field]
            assert torch.equal(value, target) if torch.is_tensor(value) else value == target
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    assert torch.equal(torch.get_rng_state(), rng[0]) and torch.equal(torch.cuda.get_rng_state(), rng[1])
    return fresh, other


def main(a):
    if a.model not in ("tiny", "small"):
        raise ValueError("Use tiny or small for the simultaneous FP32 and multi-trajectory comparison")
    models = {name: build(a, name, 2026) for name in ("native", "compact", "indexed")}
    models["native_repeat"] = build(a, "native", 2026)
    cfg = replace(configuration(a), compute_dtype="float32", embedding_precision="A")
    oracle = GPT(cfg).cuda()
    oracle.init_weights()
    oracle.load_state_dict(models["native"][0].state_dict())
    oracle.configure_attention_backend("cuda", "sdpa")
    opt = oracle.setup_optimizer()
    for group in opt.param_groups:
        group["lr"] *= .01
    models["fp32"] = oracle, opt
    torch.set_float32_matmul_precision("highest")
    with a.out.open("x") as stream, torch.compiler.set_stance("force_eager"):
        for i in range(4):
            if i == 2:
                # Fork from the exact same post-step state, excluding prior run-to-run noise.
                models["resume"] = save_load(*models["indexed"], a, "indexed")
            x, y, docs = batch(a, 700+i)
            summaries, values = {}, {}
            for key, (model, opt) in models.items():
                opt.zero_grad(set_to_none=True)
                prev = torch.cat([p.detach().flatten().float() for p in model.parameters() if p.requires_grad])
                loss = model(x, y, document_ids=docs)
                loss.backward()
                # Before any optimizer-side processing.
                raw = torch.cat([p.grad.detach().flatten().float() for p in model.parameters() if p.requires_grad])
                opt.step()
                vals = snapshot(model, opt)
                vals["gradient"] = raw
                vals["update"] = vals["parameters"] - prev
                if not vals["update"].count_nonzero() or not torch.isfinite(loss):
                    raise ArithmeticError("invalid training step")
                values[key] = vals
                summaries[key] = dict(loss=loss.item(), **{n: v.norm().item() for n, v in vals.items()})
            for key in models:
                for ref in ("native", "fp32", "indexed"):
                    if key == ref:
                        continue
                    summaries[key]["relative_to_"+ref] = {
                        n:relative(v, values[ref][n]) for n,v in values[key].items()}
            print(json.dumps(dict(step=i+1, results=summaries, model=a.model, length=a.length,
                                  batch=a.batch, restored_at_step_2=i >= 2), allow_nan=False),
                  file=stream, flush=True)
            print(i+1, summaries["indexed"]["relative_to_native"])
        with torch.no_grad():
            prefixes = {}
            for name, (net, _) in models.items():
                seq = x[:1, :16]
                net.eval()
                for _ in range(8):
                    seq = torch.cat([seq, net(seq)[:, -1].argmax(-1, keepdim=True)], 1)
                prefixes[name] = seq[0, 16:].tolist()
            print(json.dumps(dict(greedy=prefixes)), file=stream)


if __name__ == "__main__":
    main(parser().parse_args())
