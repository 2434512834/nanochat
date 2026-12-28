"""Offline Qwen cache, generation, and checkpoint round-trip smoke test."""
import gc
import json
import tempfile
import traceback
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from transformers import AutoTokenizer
from scripts.qwen_quant_check import load


@torch.no_grad()
def inference(model, ids):
    model.eval()
    full = model(ids, use_cache=False).logits[:, -1].float()
    past = model(ids[:, :-1], use_cache=True).past_key_values
    cached = model(ids[:, -1:], past_key_values=past, use_cache=True).logits[:, -1].float()
    assert torch.isfinite(full).all() and torch.isfinite(cached).all()
    cosine = torch.nn.functional.cosine_similarity(full, cached).item()
    generated = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                               temperature=None, top_p=None, top_k=None, max_new_tokens=16, use_cache=True)
    assert generated.size(1) > ids.size(1)
    return full, cosine, generated[:, ids.size(1):]


def update(model, opt, ids):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = model(ids, labels=ids, use_cache=False).loss
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.item(), norm.item()


def restore_weights(model, weights, mode):
    if mode in ("nf4", "fp4"):
        from bitsandbytes.nn import Linear4bit, Params4bit
        for name, module in model.named_modules():
            if isinstance(module, Linear4bit):
                key = name + ".weight"
                stats = {k: weights.pop(k) for k in list(weights) if k.startswith(key + ".")}
                module.weight = Params4bit.from_prequantized(weights[key], stats, module=module)
                assert module.weight.quant_type == mode
    model.load_state_dict(weights, strict=True)


def check(mode, tok, ids, result):
    model = load(mode)
    logits, cos, tokens = inference(model, ids)
    result.update(cache_cos=cos, generation=tok.decode(tokens[0]))
    print(mode, result, flush=True)
    train = mode in ("bf16", "fp8")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"state.pt"
        opt = mixed_optimizer(model, lr=1e-5) if train else None
        if train:
            result["first"] = update(model, opt, ids)
        torch.save((model.state_dict(), opt.state_dict() if train else None), path)
        result["bytes"] = path.stat().st_size
        if train:
            result["next"] = update(model, opt, ids)
            logits, _, tokens = inference(model, ids)
        del opt, model
        gc.collect()
        torch.cuda.empty_cache()
        model = load(mode)
        weights, state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        restore_weights(model, weights, mode)
        if train:
            opt = mixed_optimizer(model, lr=1e-5)
            opt.load_state_dict(state)
            result["resumed"] = update(model, opt, ids)
        restored, _, new_tokens = inference(model, ids)
        result.update(max_diff=(logits-restored).abs().max().item(),
                      same_generation=torch.equal(tokens, new_tokens))
        assert result["same_generation"] and result["max_diff"] == 0
        assert cos > .99


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    prompt = tok.apply_chat_template([dict(role="user", content="中国的首都是哪里？请简短回答。")],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    out = Path("outputs/downstream")
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for mode in ("bf16", "fp8", "int8", "nf4", "fp4"):
        row = report[mode] = {"length": ids.size(1)}
        try:
            check(mode, tok, ids, row)
        except Exception:
            row["error"] = traceback.format_exc()[-1600:]
        print(row, flush=True)
        (out/"qwen.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        gc.collect()
        torch.cuda.empty_cache()
    if any("error" in row for row in report.values()):
        raise SystemExit(1)
