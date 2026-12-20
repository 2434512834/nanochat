"""Offline Qwen3 CUDA diagnostic. Run with python -m scripts.qwen_quant_check MODE."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nanochat.fp8 import Float8Linear, convert_to_float8_training


def batches(path, tokenizer, count):
    with path.open(encoding="utf8") as f:
        raw = f.read(2_000_000)
    records, pos = [], raw.index("[") + 1
    decoder = json.JSONDecoder()
    for _ in range(2000):
        pos = raw.index("[", pos)
        turns, pos = decoder.raw_decode(raw, pos)
        records.append("\n".join(t.replace(" ", "") for t in turns))
    ids = tokenizer.encode(tokenizer.eos_token.join(records))
    return torch.tensor(ids[:count*128], device="cuda").reshape(count, 128)


def load(mode):
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B", local_files_only=True, dtype=torch.bfloat16
    ).eval()
    if mode == "fp8":
        convert_to_float8_training(model, module_filter_fn=lambda _, name: name != "lm_head")
        assert sum(isinstance(m, Float8Linear) for m in model.modules()) == 196
    elif mode != "bf16":
        import bitsandbytes as bnb
        for name, layer in list(model.model.named_modules()):
            if isinstance(layer, torch.nn.Linear):
                dims = (layer.in_features, layer.out_features)
                if mode == "int8":
                    new = bnb.nn.Linear8bitLt(*dims, bias=False, has_fp16_weights=False, threshold=6.)
                else:
                    new = bnb.nn.Linear4bit(*dims, bias=False, compute_dtype=torch.bfloat16, quant_type=mode)
                assert layer.bias is None
                new.load_state_dict(layer.state_dict())
                model.model.set_submodule(name, new)
    return model.cuda().eval()


def similarity(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return [torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
            ((a-b).norm()/a.norm().clamp_min(1e-20)).item()]


@torch.no_grad()
def evaluate(m, val):
    losses = []
    for x in val.split(4):
        losses.append(m(x, labels=x, use_cache=False).loss.item())
    assert all(map(math.isfinite, losses))
    return math.exp(sum(losses)/len(losses))


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def peak():
    return torch.cuda.max_memory_allocated()/2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["bf16", "fp8", "int8", "nf4", "fp4"])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    mode = args.mode
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    val = batches(args.data/"LCCC-base_valid.json", tok, 64)
    train = batches(args.data/"LCCC-base_train.json", tok, 100)
    out = Path("outputs/qwen_quant")
    out.mkdir(parents=True, exist_ok=True)
    m = load(mode)
    result = dict(mode=mode, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    def save():
        (out/f"{mode}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with torch.no_grad():
        x = val[:4]
        def forward():
            return m(x, use_cache=False, logits_to_keep=1)
        for _ in range(5):
            forward()
        torch.cuda.reset_peak_memory_stats()
        start = sync()
        for _ in range(30):
            forward()
        result.update(prefill_tps=30*x.numel()/(sync()-start), prefill_MiB=peak())
        result["ppl"] = evaluate(m, val)
        print(result, flush=True)
        save()
        states = m(x, use_cache=False, logits_to_keep=1, output_hidden_states=True).hidden_states[1:]
        ref = out/"hidden.pt"
        if mode == "bf16":
            torch.save([v.cpu() for v in states], ref)
        else:
            result["hidden_cos_relerr"] = [similarity(a,b.cpu()) for a,b in
                zip(torch.load(ref, weights_only=True),states,strict=True)]
        del states
        save()
    if mode not in ("bf16","fp8"):
        return
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, fused=True)
    result["loss"] = []
    result["grad_norm"] = []
    for i, x in enumerate(train.split(1)):
        if i == 10:
            torch.cuda.reset_peak_memory_stats()
            start = sync()
        opt.zero_grad(set_to_none=True)
        loss = m(x, labels=x, use_cache=False).loss
        loss.backward()
        if i == 0:
            grads = {k:p.grad.cpu() for k,p in m.model.layers.named_parameters() if p.ndim == 2}
            ref = out/"grad.pt"
            if mode == "bf16":
                torch.save(grads, ref)
            else:
                baseline = torch.load(ref, weights_only=True, mmap=True)
                result["grad_cos_relerr"] = {k:similarity(baseline[k],g) for k,g in grads.items()}
                del baseline
            del grads
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        result["loss"].append(loss.item())
        result["grad_norm"].append(norm.item())
        if i%25 == 0:
            print(i, loss.item(), norm.item(), flush=True)
    result.update(train_tps=90*128/(sync()-start), train_MiB=peak())
    opt.zero_grad(set_to_none=True)
    result["final_ppl"] = evaluate(m.eval(), val)
    save()
    print(result["train_tps"], result["final_ppl"])


if __name__ == "__main__":
    main()
