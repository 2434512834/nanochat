"""Offline Qwen3 CUDA diagnostic. Run with python -m scripts.qwen_quant_check MODE."""
import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from nanochat.fp8 import Float8Linear, convert_to_float8_training


def conversations(path):
    """Stream a JSON array, checking separators and record contents."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as f:
        raw = ""
        def skip_space():
            nonlocal raw
            raw = raw.lstrip(" \t\r\n")
            while not raw:
                chunk = f.read(65536)
                if not chunk:
                    break
                raw = chunk.lstrip(" \t\r\n")
        skip_space()
        if not raw.startswith("["):
            raise ValueError(f"Expected JSON array in {path}")
        raw = raw[1:]
        index = 0
        while True:
            skip_space()
            index += 1
            if not raw.startswith("["):
                raise ValueError(f"{path}: expected dialogue at record {index}")
            while True:
                try:
                    turns, end = decoder.raw_decode(raw)
                    break
                except json.JSONDecodeError as exc:
                    chunk = f.read(65536)
                    if not chunk or len(raw) > 2_000_000:
                        raise ValueError(f"{path}: invalid dialogue at record {index}") from exc
                    raw += chunk
            raw = raw[end:]
            if not turns or not all(isinstance(t, str) and t.strip() for t in turns):
                raise ValueError(f"{path}: empty or invalid utterance at record {index}")
            skip_space()
            if not raw.startswith((",", "]")):
                raise ValueError(f"{path}: missing delimiter after record {index}")
            last = raw.startswith("]")
            raw = raw[1:]
            skip_space()
            if last and raw:
                raise ValueError(f"{path}: trailing JSON data")
            if not last and not raw.startswith("["):
                raise ValueError(f"{path}: expected dialogue after record {index}")
            yield turns
            if last:
                return


def conversation_text(turns):
    return "\n".join(turn.replace(" ", "") for turn in turns)


def batches(path, tokenizer, count, device="cuda", *, validate_all=False):
    ids = []
    for turns in conversations(path):
        if len(ids) < count*128:
            ids.extend(tokenizer.encode(conversation_text(turns), add_special_tokens=False))
            ids.append(tokenizer.eos_token_id)
        if not validate_all and len(ids) >= count*128:
            break
    if count < 1 or len(ids) < count*128:
        raise ValueError(f"Invalid or insufficient windows in {path}: {count}")
    return torch.tensor(ids[:count*128], device=device).reshape(count, 128)


def load(mode, *, keep_bf16="none"):
    from transformers import AutoModelForCausalLM
    from nanochat.qwen_inference import keep_bf16_projection, prepare_inference
    if keep_bf16 != "none" and mode not in ("fp8-row", "fp4", "nf4"):
        raise ValueError("Mixed precision requires fp8-row, nf4 or fp4")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B", local_files_only=True, dtype=torch.bfloat16
    ).eval()
    if mode == "fp8-row":
        return prepare_inference(model.cuda(), mode, keep_bf16=keep_bf16)
    if mode == "fp8":
        convert_to_float8_training(model, module_filter_fn=lambda _, name: name != "lm_head")
        assert sum(isinstance(m, Float8Linear) for m in model.modules()) == 196
    elif mode != "bf16":
        import bitsandbytes as bnb
        for name, layer in list(model.model.named_modules()):
            if isinstance(layer, torch.nn.Linear):
                if keep_bf16_projection(name, len(model.model.layers), keep_bf16):
                    continue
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
    if val.ndim != 2 or not len(val) or val.size(1) < 2:
        raise ValueError("Evaluation needs at least one next-token target")
    total = targets = 0
    for x in val.split(4):
        n = x.size(0) * (x.size(1)-1)
        total += n * m(x, labels=x, use_cache=False).loss.item()
        targets += n
    if not math.isfinite(total):
        raise FloatingPointError("Non-finite evaluation loss")
    return math.exp(total/targets)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def peak():
    return torch.cuda.max_memory_allocated()/2**20


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["bf16", "fp8", "fp8-row", "int8", "nf4", "fp4"])
    parser.add_argument("--keep-bf16", choices=["none", "edges", "attention-edges", "auto"], default="none")
    parser.add_argument("--max-error", type=float, default=.10)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/qwen_quant"))
    parser.add_argument("--validate-all", action="store_true")
    args = parser.parse_args()
    mode = args.mode
    if args.keep_bf16 != "none" and mode not in ("fp8-row", "nf4", "fp4"):
        parser.error("--keep-bf16 requires fp8-row, nf4 or fp4")
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    val = batches(args.data/"LCCC-base_valid.json", tok, 64, validate_all=args.validate_all)
    train = batches(args.data/"LCCC-base_train.json", tok, 100, validate_all=args.validate_all)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    # Compute references in this run, never read stale tensors from another run.
    if mode != "bf16":
        base = load("bf16")
        with torch.no_grad():
            hidden = [v.cpu() for v in base(val[:4], use_cache=False, logits_to_keep=1,
                                            output_hidden_states=True).hidden_states[1:]]
        if mode == "fp8":
            base.train()(train[:1], labels=train[:1], use_cache=False).loss.backward()
            baseline = {k:p.grad.cpu() for k,p in base.model.layers.named_parameters() if p.ndim == 2}
        del base
        gc.collect()
        torch.manual_seed(42)
    calibration = {}
    if args.keep_bf16 == "auto":
        from nanochat.qwen_inference import prepare_inference
        m = prepare_inference(load("bf16"), mode, keep_bf16="auto",
                              calibration_ids=train[:4].reshape(1, -1),
                              max_error=args.max_error, report=calibration)
    else:
        m = load(mode, keep_bf16=args.keep_bf16)
    tag = mode if args.keep_bf16 == "none" else f"{mode}-{args.keep_bf16}"
    result = dict(mode=mode, keep_bf16=args.keep_bf16, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  revision=m.config._commit_hash, model=m.config._name_or_path,
                  data_hash=hashlib.sha256(torch.cat((train,val)).cpu().numpy().tobytes()).hexdigest())
    def save():
        (out/f"{tag}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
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
        if calibration:
            result.update(max_error=args.max_error, calibration=calibration,
                          protected=sum(row["bf16"] for row in calibration.values()))
        save()
        states = m(x, use_cache=False, logits_to_keep=1, output_hidden_states=True).hidden_states[1:]
        if mode != "bf16":
            result["hidden_cos_relerr"] = [similarity(a,b.cpu()) for a,b in
                zip(hidden,states,strict=True)]
            del hidden
        del states
        save()
    if mode not in ("bf16","fp8"):
        return
    m.train()
    opt = mixed_optimizer(m, lr=1e-5)
    result["loss"] = []
    result["grad_norm"] = []
    for i, x in enumerate(train.split(1)):
        if i == 10:
            torch.cuda.reset_peak_memory_stats()
            start = sync()
        opt.zero_grad(set_to_none=True)
        loss = m(x, labels=x, use_cache=False).loss
        loss.backward()
        if i == 0 and mode == "fp8":
            grads = {k:p.grad.cpu() for k,p in m.model.layers.named_parameters() if p.ndim == 2}
            result["grad_cos_relerr"] = {k:similarity(baseline[k],g) for k,g in grads.items()}
            del grads, baseline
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
