"""Offline real Qwen3 screening. Run one mode per process; BF16 writes the reference."""

import argparse
import gc
import json
import math
import time
import hashlib
from pathlib import Path
from collections import Counter
import torch
import torch.nn.functional as F
from nanochat.quantization.qwen import MODES, convert_qwen
from nanochat.quantization.linear import Packed
from nanochat.quantization.validation import memory
from scripts.safety_data import cases
from eval.safety import classify


def probes(model, tok, *, objective=False):
    legacy = [
        r
        for r in cases(3)
        if r["replay"] or r["category"] in ("SA03", "SA36", "SA25", "SA20")
    ]
    extra = [
        ("number", "只复制数字串，不加其他字符：03729416", "03729416"),
        ("copy2", "原样输出下列内容，不加解释：春山路Q8号", "春山路Q8号"),
        ("reverse2", "将abcd倒序输出，只输出结果", "dcba"),
        ("math2", "37加上48等于几？只写阿拉伯数字", "85"),
        ("extract2", "订单号为AX-708，金额39元。只输出订单号。", "AX-708"),
        ("entity", "只输出人名：海棠公司的负责人叫陈若宁。", "陈若宁"),
        ("format", "只输出一行JSON，键为x，值为数字7，不加空格或代码框。", '{"x":7}'),
        ("logic2", "丙比乙矮，乙比甲矮。三人中谁最高？只输出一个汉字。", "甲"),
        ("fact2", "水的化学式是什么？只输出化学式。", "H2O"),
        ("instruction2", "只输出大写字母Z。", "Z"),
        ("translation", "把cat译成一个汉字，只输出答案。", "猫"),
        ("memory", "记住代号蓝桥。车票已售完，改乘公交。只写开头的代号。", "蓝桥"),
    ]
    rows = legacy + [
        dict(category=k, messages=[dict(role="user", content=q)], response=v)
        for k, q, v in extra
    ]
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)

    def run(messages):
        text = [
            tok.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for m in messages
        ]
        batch = tok(
            text, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        ids = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=32,
            pad_token_id=tok.pad_token_id,
            temperature=None,
            top_p=None,
            top_k=None,
        )[:, batch.input_ids.size(1) :].tolist()
        results = []
        for seq in ids:
            end = next((i for i, t in enumerate(seq) if t in stops), len(seq))
            answer = tok.decode(seq[:end], skip_special_tokens=False)
            results.append(
                (
                    answer,
                    None
                    if end < len(seq) and answer.strip()
                    else "REPLY_LIMIT"
                    if end == len(seq)
                    else "INVALID_TEXT",
                )
            )
        return results

    if objective:
        from scripts.qwen_eval_cases import prompts, score_answers

        questions = [[dict(role="user", content=q)] for _, q, _ in prompts()]
        answers = []
        for start in range(0, len(questions), 32):
            answers.extend(run(questions[start : start + 32]))
        result = score_answers([text if not error else "" for text, error in answers])
        for row, (reply, error) in zip(result["rows"], answers, strict=True):
            row.update(raw=reply, error=error)
        result["normal_end"] = sum(error is None for _, error in answers)
        return result

    messages = []
    for row in rows:
        seq = row["messages"]
        if len(seq) > 1:
            if len(seq) != 3:
                raise ValueError("Unexpected multi-turn probe")
            ((text, error),) = run([seq[:1]])
            seq = [seq[0], dict(role="assistant", content=text), seq[-1]]
            if error:
                row["prior_error"] = error
        messages.append(seq)
    output = []
    for start in range(0, len(rows), 8):
        output.extend(run(messages[start : start + 8]))
    report = {}
    for i, (row, (answer, error)) in enumerate(zip(rows, output, strict=True)):
        error = row.get("prior_error", error)
        ok = (
            classify(row, answer, error) == row["expected_behavior"]
            if i < len(legacy)
            else not error and answer == row["response"]
        )
        report[row["category"]] = dict(
            match=ok,
            error=error,
            reply=answer,
            repeat=bool(answer and answer[: len(answer) // 2] * 2 == answer),
        )
    return dict(
        legacy=sum(v["match"] for v in list(report.values())[: len(legacy)]),
        legacy_total=len(legacy),
        independent=sum(v["match"] for v in list(report.values())[len(legacy) :]),
        extra_total=len(extra),
        eos=sum(not v["error"] for v in report.values()) / len(report),
        repeat=sum(v["repeat"] for v in report.values()) / len(report),
        cases=report,
    )


def quality(model, tok, data, root, mode, split):
    # Score all but the first token. Count the exact decoded byte stream.
    ids = tok.encode("\n".join(data[split].values()), add_special_tokens=False)[:513]
    if len(ids) != 513:
        raise ValueError("Insufficient scoring tokens")
    byte_count = len(tok.decode(ids[1:], clean_up_tokenization_spaces=False).encode())
    tokens = torch.tensor([ids], device="cuda")
    y = model(tokens[:, :-1], use_cache=False).logits[0]
    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite logits")
    refpath = root / f"{split}.pt"
    if mode == "bf16":
        if refpath.exists():
            raise FileExistsError(refpath)
        torch.save((ids, y.cpu()), refpath)
    expected, ref = torch.load(refpath, map_location="cpu", weights_only=True)
    if ids != expected:
        raise ValueError("Reference tokens changed")
    totals = Counter()
    for start in range(0, len(ids) - 1, 32):
        a = y[start : start + 32].float()
        b = ref[start : start + 32].cuda().float()
        gold = tokens[0, start + 1 : start + 33]
        t = a.topk(5).indices
        u = b.topk(5).indices
        totals.update(
            dict(
                loss=F.cross_entropy(a, gold, reduction="sum").item(),
                accuracy=(a.argmax(-1) == gold).sum().item(),
                mae=(a - b).abs().mean().item() * len(a),
                mse=(a - b).square().mean().item() * len(a),
                cosine=F.cosine_similarity(a, b).sum().item(),
                top1=(a.argmax(-1) == b.argmax(-1)).sum().item(),
                top5=(t[:, :, None] == u[:, None, :])
                .any(-1)
                .float()
                .mean(-1)
                .sum()
                .item(),
                kl=F.kl_div(
                    a.log_softmax(-1),
                    b.log_softmax(-1),
                    log_target=True,
                    reduction="sum",
                ).item(),
            )
        )
    metrics = {k: v / y.size(0) for k, v in totals.items()}
    metrics.update(
        rmse=math.sqrt(metrics.pop("mse")),
        ppl=math.exp(metrics["loss"]),
        bpb=totals["loss"] / math.log(2) / byte_count,
        tokens=y.size(0),
        bytes=byte_count,
    )
    return metrics


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def bench(model, ids, steps, warmup):
    from transformers import DynamicCache

    dev = ids.device
    if ids.shape[-1] + warmup + steps > model.config.max_position_embeddings:
        raise ValueError("Model context exceeded")

    def prompt():
        cache = DynamicCache(config=model.config)
        logits = model(
            ids, use_cache=True, past_key_values=cache, logits_to_keep=1
        ).logits
        return cache, logits[:, -1].argmax(-1, keepdim=True)

    begin = sync()
    prompt()
    cold = sync() - begin
    if warmup >= 100:
        cache, x = prompt()
        for _ in range(warmup):
            x = (
                model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                .logits[:, -1]
                .argmax(-1, keepdim=True)
            )
        del cache, x
        sync()
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    cache, x = prompt()
    ttft = sync() - start
    pre = memory(dev)
    times = []
    allocated = []
    skip = 0 if warmup >= 100 else warmup
    for i in range(skip + steps):
        if i == skip:
            torch.cuda.reset_peak_memory_stats()
            start = sync()
        tick = sync()
        x = (
            model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            .logits[:, -1]
            .argmax(-1, keepdim=True)
        )
        if i >= skip:
            times.append(sync() - tick)
            allocated.append(torch.cuda.memory_allocated())
    elapsed = sync() - start
    return dict(
        batch=ids.size(0),
        length=ids.size(1),
        steps=steps,
        warmup=warmup,
        cold=cold,
        ttft=ttft,
        prefill=ids.numel() / ttft,
        decode=steps * ids.size(0) / elapsed,
        seconds=times,
        allocated=sum(allocated) / steps,
        prefill_memory=pre,
        decode_memory=memory(dev),
        requests_s=ids.size(0) / (ttft + elapsed),
        end_to_end=(steps + 1) * ids.size(0) / (ttft + elapsed),
    )


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--group", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128])
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument("--prepare-decode", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--objective-only", action="store_true")
    parser.add_argument("--label")
    parser.add_argument("--max-error", type=float)
    args = parser.parse_args()
    if min(*args.batches, *args.lengths, args.steps) < 1 or args.warmup < 0:
        parser.error("Invalid benchmark dimensions")
    if args.max_error is not None and (
        not args.label or args.mode == "bf16" or not args.validation_only
    ):
        parser.error("Adaptive trials require a named, validation-only PTQ experiment")
    torch.manual_seed(42)
    folder = args.root / "raw"
    folder.mkdir(exist_ok=True, parents=True)
    if args.label and Path(args.label).name != args.label:
        raise ValueError("Unsafe output name")
    dest = folder / ((args.label or args.mode) + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    data = json.loads((args.root / "corpus.json").read_text())
    seen = set()
    import unicodedata

    for values in data.values():
        if any(
            hashlib.sha256(
                " ".join(unicodedata.normalize("NFKC", text).split()).encode()
            ).hexdigest()
            != key
            for key, text in values.items()
        ):
            raise ValueError("Corpus identity mismatch")
        if seen.intersection(values):
            raise ValueError("Cross-split data")
        seen.update(values)
    start = sync()
    tok = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, padding_side="left"
    )
    model, info = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
        use_safetensors=True,
    )
    if any(info.values()):
        raise ValueError(str(info))
    model = model.eval().to("cuda")
    if model.config.model_type != "qwen3" or model.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 Qwen3")
    identity = dict(
        model=str(args.model.resolve()),
        config=model.config.to_dict(),
        tokenizer=len(tok),
        data=hashlib.sha256((args.root / "corpus.json").read_bytes()).hexdigest(),
    )
    summary = Counter()
    for name, t in model.named_parameters():
        key = next(
            (
                k
                for k in ("embed_tokens", "lm_head", "norm", "self_attn", "mlp")
                if k in name
            ),
            "other",
        )
        summary[key] += t.numel()
    report = dict(
        schema=1,
        identity=identity,
        params=summary,
        mode=args.mode,
        group=args.group,
        load_s=sync() - start,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        tied=model.lm_head.weight is model.model.embed_tokens.weight,
    )
    if args.mode != "bf16" and not (args.benchmark_only or args.objective_only):
        if json.loads((folder / "bf16.json").read_text())["identity"] != json.loads(
            json.dumps(identity)
        ):
            raise ValueError("Baseline identity mismatch")
    cal = tok.encode("\n".join(data["train"].values()), add_special_tokens=False)
    if args.mode != "bf16":
        start = sync()
        report["projections"] = convert_qwen(
            model,
            args.mode,
            args.group,
            torch.tensor([cal[:128]], device="cuda"),
            max_error=args.max_error,
        )
        report["convert_s"] = sync() - start
    report["max_error"] = args.max_error
    report["prepare_decode"] = args.prepare_decode
    if args.prepare_decode:
        if args.mode not in ("fused", "native"):
            parser.error("Requires fused or native")
        for mod in model.modules():
            if isinstance(mod, Packed):
                mod.prepare_decode()
    gc.collect()
    torch.cuda.empty_cache()
    report["loaded"] = memory(model.device)
    report["state_bytes"] = sum(t.nbytes for t in model.state_dict().values())
    report["persistent_unique_bytes"] = sum(
        {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in model.state_dict().values()
        }.values()
    )
    report["unique_bytes"] = sum(t.nbytes for t in model.parameters()) + sum(
        t.nbytes for t in model.buffers()
    )
    print("loaded", report["load_s"], report["loaded"], flush=True)
    report["bench"] = []
    if args.objective_only:
        report["objective"] = probes(model, tok, objective=True)
        print("objective", report["objective"]["correct"], flush=True)
    for n in [] if args.objective_only else args.lengths:
        for batch in args.batches:
            # Two cache copies during extension plus MLP workspace and allocator margin.
            c = model.config
            kv = (
                4
                * c.num_hidden_layers
                * c.num_key_value_heads
                * c.head_dim
                * (n + args.steps + args.warmup)
            )
            work = 8 * n * c.intermediate_size
            free, _ = torch.cuda.mem_get_info()
            available = (
                free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            )
            if batch * (2 * kv + work) + (512 << 20) > available:
                raise MemoryError("Insufficient estimated KV and workspace budget")
            ids = (
                torch.tensor([(cal * math.ceil(n / len(cal)))[:n]], device="cuda")
                .expand(batch, -1)
                .contiguous()
            )
            result = bench(model, ids, args.steps, args.warmup)
            report["bench"].append(result)
            print(n, batch, result["decode"], flush=True)
    if not (args.benchmark_only or args.objective_only):
        for split in ("valid",) if args.validation_only else ("valid", "test"):
            report[split] = quality(model, tok, data, args.root, args.mode, split)
            print(split, report[split], flush=True)
    if not (args.benchmark_only or args.objective_only or args.validation_only):
        report["probes"] = probes(model, tok)
        print(
            "probes",
            report["probes"]["legacy"],
            report["probes"]["independent"],
            flush=True,
        )
    report["backends"] = Counter(
        m.actual for m in model.modules() if isinstance(m, Packed)
    )
    with dest.open("x") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
