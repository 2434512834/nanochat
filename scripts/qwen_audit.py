"""Offline regression probes for Qwen3-0.6B. No changes to model weights on disk."""
import argparse
import gc
import json
import math
from pathlib import Path
from statistics import median
import tempfile
import traceback

import torch
from transformers import AutoTokenizer
from nanochat.fp8 import Float8Linear
from nanochat.fp8_triton import cast_fp8
from scripts.qwen_quant_check import batches, load, sync, peak


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


@torch.no_grad()
def measure(model, tok, rows, reference):
    def last(x, **kw):
        return model(x, logits_to_keep=1, **kw)
    metrics = {}
    for n in (1, 15, 16, 17, 31, 127, 128, 511, 1024, 4096):
        x = rows.flatten()[:n][None]
        y = last(x, use_cache=False).logits
        assert torch.isfinite(y).all()
        if n > 1:
            cache = last(x[:, :-1], use_cache=True).past_key_values
            z = last(x[:, -1:], past_key_values=cache, use_cache=True).logits
            assert torch.isfinite(z).all()
            metrics[n] = [cosine(y,z).item(), bool(y.argmax() == z.argmax())]
    del cache
    scores = []
    masks = []
    top = []
    for x in rows.split(4):
        logits = model(x, use_cache=False).logits[:, :-1].float()
        scores.append(torch.nn.functional.cross_entropy(logits.transpose(1,2), x[:,1:], reduction="none"))
        masks.append((x[:,1:] != tok.eos_token_id) & (x[:,:-1] != tok.eos_token_id))
        top.append(logits.argmax(-1))
        del logits
    loss = torch.cat(scores)
    mask = torch.cat(masks)
    ids = torch.cat(top)
    if reference is None:
        reference = ids
    assert torch.isfinite(loss).all()
    x = rows[:8]
    together = last(x, use_cache=False).logits
    separate = torch.cat([last(v, use_cache=False).logits for v in x.split(1)])
    # Measure batch effects on 64 independent prompts, with no padding.
    a, b = [], []
    for block in rows.split(8):
        a.append(last(block, use_cache=False).logits.argmax(-1))
        b.extend(last(v, use_cache=False).logits.argmax(-1) for v in block.split(1))
    questions = ["中国的首都是哪里？", "请用一个词回答，水结冰之后是什么？",
                 "请只重复以下六位数：384102", "只输出计算结果，17加26等于几？",
                 "将 apple 翻译成中文，只输出译文。", "请把字母ABC按倒序输出。"]
    text = [tok.apply_chat_template([dict(role="user",content=q)], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) for q in questions]
    def generate(prompts):
        batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        out = model.generate(**batch, do_sample=False, top_k=None, top_p=None, temperature=None,
                             max_new_tokens=12, use_cache=True)
        return tok.batch_decode(out[:,batch.input_ids.size(1):], skip_special_tokens=True)
    answers = generate(text)
    single = [generate([q])[0] for q in text]
    # One prompt, fixed number of incremental decode steps, exclude prefill.
    def decode():
        o = last(rows[:1], use_cache=True)
        start = sync()
        for _ in range(24):
            o = last(o.logits[:, -1].argmax(-1,keepdim=True), past_key_values=o.past_key_values,
                     use_cache=True)
        return 24/(sync()-start)
    decode()
    torch.cuda.reset_peak_memory_stats()
    speed = [decode() for _ in range(3)]
    mem = peak()
    start = sync()
    for _ in range(20):
        last(rows[:4], use_cache=False)
    prefill = 20*4*128/(sync()-start)
    return dict(ppl=loss.mean().exp().item(), within_ppl=loss[mask].mean().exp().item(),
                valid=int(mask.sum()), top1_agree=(ids == reference).float().mean().item(),
                batch_flips=int((torch.cat(a)!=torch.cat(b)).sum()),
                batch_min_cos8=cosine(together,separate).min().item(), cache=metrics,
                prompts=questions, batched=answers, single=single, decode_tps=median(speed),
                decode_trials=speed, decode_peak_mib=mem, prefill_tps=prefill), reference


def edge_cases(tok):
    from scripts.qwen_quant_check import evaluate
    from nanochat.qwen_runtime import resolve_qwen
    from types import SimpleNamespace
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"step-2").mkdir()
        (root/"step-2/config.json").write_text('{"model_type":"qwen3"}')
        (root/"step-2/model.safetensors").write_bytes(b"fixture")
        (root/"step-2/tokenizer.json").write_text("{}")
        (root/"step-9").mkdir()
        (root/"step-9/nanochat_qwen.json").write_text('{"mode":"nf4","step":9}')
        out["metadata_only_selected"] = resolve_qwen(root, None).name
        assert out["metadata_only_selected"] == "step-2"
        path = root/"bad.json"
        sample = json.dumps(["甲乙丙丁"]*80)
        for kind, raw in (("no_separator",'[["甲"]'+sample+"]"),("extra_commas","[,,,"+sample+"]"),
                          ("truncated","["+sample),("empty_dialogues",json.dumps([[]]*128))):
            path.write_text(raw)
            try:
                x = batches(path, tok, 1, "cpu", validate_all=True)
                out[kind] = dict(accepted=True, unique=int(x.unique().numel()))
            except ValueError:
                out[kind] = dict(accepted=False)
            assert not out[kind]["accepted"], kind
    class KnownLoss:
        def __call__(self, x, **kw):
            return SimpleNamespace(loss=x.float().mean())
    fixture = torch.tensor([[1.],[1.],[1.],[1.],[3.]]).repeat(1,2)
    out["uneven_ppl"] = dict(observed=evaluate(KnownLoss(),fixture), expected=math.exp(1.4))
    assert math.isclose(out["uneven_ppl"]["observed"],math.exp(1.4))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True, padding_side="left")
    rows = batches(args.data/"LCCC-base_valid.json", tok, 64)
    report = dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),edges=edge_cases(tok))
    print(report,flush=True)
    reference = None
    for mode in ("bf16","fp8","triton","int8","nf4","fp4"):
        model = None
        try:
            model = load("fp8" if mode=="triton" else mode)
            if mode == "triton":
                for layer in model.modules():
                    if isinstance(layer, Float8Linear):
                        layer.cast_fp8 = cast_fp8
            report[mode], reference = measure(model, tok, rows, reference)
            print(mode,report[mode]["ppl"],report[mode]["decode_tps"],flush=True)
        except Exception:
            report[mode] = dict(error=traceback.format_exc())
            print(report[mode],flush=True)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            (args.output/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if any("error" in v for v in report.values() if isinstance(v,dict)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
