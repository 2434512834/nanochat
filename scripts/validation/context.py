"""Keep physical capacity, an actual update and scored comprehension as separate evidence."""
import gc
import random

from .generation import LocalGenerator, load, selection
from .reports import digest, encode, overall, read, save

KINDS = ("single", "multiple", "binding", "update", "multihop", "summary")
POSITIONS = ("head", "middle", "tail")
AXES = ("configured", "loaded", "computed", "trained", "inferred", "understood")


def facts(kind, seed):
    """Each tuple contains a focal document, remote document, request and private reference."""
    rng = random.Random(seed)
    x, y = rng.sample(range(10000, 99999), 2)
    a, b = rng.sample(("林夏", "江远", "庄雨", "吴凡", "安宁"), 2)
    place, other = rng.sample(("南宁", "徐州", "宁波", "保定", "威海"), 2)
    task = {
        "single": (f"松塔编号{x}", f"橡果编号{y}", "松塔编号", str(x)),
        "multiple": (f"松塔编号{x}", f"橡果编号{y}", "两个编号，按松塔/橡果顺序以/连接", f"{x}/{y}"),
        "binding": (f"{a}负责灯塔，{b}负责山谷", f"{a}住{place}，{b}住{other}", "灯塔负责人住在哪个城市", place),
        "update": (f"最终公告：灯塔迁到{place}", f"旧档案：灯塔位于{other}", "据最终公告，灯塔现在的城市", place),
        "multihop": (f"松塔由{a}负责，{b}负责橡果", f"{a}属甲组，{b}属乙组。甲组驻{place}，乙组驻{other}",
                     "松塔所属负责人的组驻在哪个城市", place),
        "summary": (f"灯塔项目负责人为{a}，预算{x}元", f"灯塔项目在{place}竣工，山谷项目预算{y}元",
                    "用负责人/预算数字/竣工城市的形式概括灯塔项目，以/连接", f"{a}/{x}/{place}"),
    }
    return task[kind]


def fit(render, kind, position, target, seed):
    """Pack entire documents. The real chat renderer determines the measured token budget."""
    focal, remote, request, answer = facts(kind, seed)
    focal, remote = f"资料甲：{focal}。\n", f"资料乙：{remote}。\n"
    request = "只输出答案，不要解释。问题：" + request + "？"
    # Keep the remote fact far from the focal one. Document labels determine authority.
    def candidate(count, zeros=0):
        noise = [f"档案{i}：样品{(7919*i+seed)%99991}入库。\n" for i in range(count)]
        index = {"head": 0, "middle": count // 2, "tail": count}[position]
        noise.insert(index, focal)
        noise.insert(0 if position == "tail" else len(noise), remote)
        text = "".join(noise) + "填充码：" + "0" * zeros + "\n" + request
        return render([{"role": "user", "content": text}]), text.index(focal), text.index(remote)

    tokens, first, second = candidate(0)
    if len(tokens) > target:
        raise ValueError(f"Minimum {kind} prompt needs {len(tokens)} tokens, available {target}")
    # Single-digit tokenizers permit exact padding. Refuse to credit a short prompt.
    low, high = 0, max(1, target // 8)
    while len(candidate(high)[0]) <= target:
        low, high = high, high * 2
        if low > target:
            raise ValueError("Renderer does not preserve distractors")
    while low + 1 < high:
        mid = (low + high) // 2
        if len(candidate(mid)[0]) <= target:
            low = mid
        else:
            high = mid
    tokens, first, second = candidate(low)
    gap = target - len(tokens)
    for _ in range(8):
        if len(tokens) == target:
            break
        tokens, first, second = candidate(low, gap)
        gap += target - len(tokens)
        if gap < 0:
            break
    if len(tokens) != target or low < 2:
        raise ValueError(f"Cannot place two separated documents at {target} rendered tokens")
    return tokens, {"kind": kind, "position": position, "seed": seed, "answer": answer,
                    "target_input_tokens": target, "actual_input_tokens": len(tokens),
                    "prompt_sha256": digest(tokens), "focal_char": first, "remote_char": second,
                    "distractors": low}


def score(row, reply):
    from eval.fixed_scoring import score_case
    result = score_case(dict(metric="exact", scoring_rule="literal_v2", answer=row["answer"]),
                        reply["completion"])
    return {**row, "completion": reply["completion"], "generated_tokens": reply["generated_tokens"],
            "finish_reason": reply["finish_reason"],
            "correct": bool(result["strict_correct"] and reply["finish_reason"] == "eos"
                            and not reply["replacement_character_count"])}


def physical(ctx, model, length, item):
    import torch
    from nanochat.engine import KVCache
    cfg = model.config
    ids = torch.randint(cfg.vocab_size, (1, length), device=ctx.device)
    with torch.inference_mode():
        logits = model(ids, logits_mode="last")
        if not torch.isfinite(logits).all() or logits.shape != (1, 1, cfg.vocab_size):
            raise ValueError("Non-finite or incorrectly shaped full-context logits")
        # Check the actual last position as well as the origin after any dynamic growth.
        for pos in (0, length // 2, length - 1):
            cos = model.cos[0, pos, 0].float()
            sin = model.sin[0, pos, 0].float()
            epsilon = torch.finfo(model.cos.dtype).eps
            torch.testing.assert_close(cos.square() + sin.square(), torch.ones_like(cos),
                                       rtol=0, atol=3 * epsilon)
            if pos == 0 and (cos.ne(1).any() or sin.ne(0).any()):
                raise ValueError("Rotary origin is not identity")
        item.update(computed="PASS", rotary_capacity=model.rotary_capacity, phase="kv")
        cache = KVCache(batch_size=1, num_heads=cfg.n_kv_head, seq_len=length,
                        head_dim=cfg.attention_head_dim, num_layers=cfg.n_layer,
                        device=ids.device, dtype=model.compute_dtype, **model.kv_cache_options())
        model(ids[:, :-1], logits_mode="none", kv_cache=cache)
        last = model(ids[:, -1:], logits_mode="last", kv_cache=cache)
        item["kv_max_abs"] = (last.float() - logits.float()).abs().max().item()
        item["same_token"] = torch.equal(last.argmax(-1), logits.argmax(-1))
        if not item["same_token"] or cache.validate_layout() != length:
            raise ValueError("Cache length or greedy token changed")
        torch.testing.assert_close(last, logits, rtol=1e-5, atol=1e-5)
        item["kv"] = "PASS"
    return ids


def update(model, ids):
    import torch
    model.train()
    optimizer = model.setup_optimizer(matrix_optimizer="adamw", matrix_lr=0.001)
    head = model.lm_head.weight
    before = head.detach().clone()
    loss = model(ids, targets=ids.roll(-1, dims=1))
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite context training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if norm.item() <= 0:
        raise ValueError("Empty context gradient")
    optimizer.step()
    delta = (head.detach().float() - before.float()).norm()
    if not torch.isfinite(delta) or delta.item() <= 0 or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid context update")
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    return dict(loss=loss.item(), gradient_norm=norm.item(), head_delta=delta.item(),
                supervised_tokens=ids.numel())


def comprehension(ctx, gen, length, item):
    path = ctx.output / f"context-{length}.jsonl"
    results = []
    cap = min(ctx.max_new_tokens, 48)
    with path.open("x", encoding="utf8") as stream:
        for repeat in range(ctx.context_repeats):
            for i, kind in enumerate(KINDS):
                for position in POSITIONS:
                    seed = ctx.seed + repeat * len(KINDS) + i
                    prompt, row = fit(gen.render, kind, position, length - cap, seed)
                    scored = score(row, gen.tokens(prompt, cap))
                    stream.write(encode(scored) + "\n")
                    stream.flush()
                    results.append(scored)
    item["inferred"] = "PASS"
    item["phase"] = "understood"
    counts = {}
    for position in POSITIONS:
        cases = [r for r in results if r["position"] == position]
        counts[position] = {"total": len(cases), "correct": sum(r["correct"] for r in cases)}
    item["by_position"] = counts
    item["by_kind"] = {kind: sum(r["correct"] for r in results if r["kind"] == kind) for kind in KINDS}
    item["understood"] = ("FAIL" if any(not r["correct"] for r in results)
                          else "PARTIAL" if min(c["total"] for c in counts.values()) < 8 else "PASS")


def probe(ctx, length, item):
    import torch
    from nanochat.checkpoint_manager import model_config_from_checkpoint
    from nanochat.context_policy import resolve_context_policy
    directory, step = selection(ctx.checkpoint)
    meta = read(directory / f"meta_{step:06d}.json")
    config = model_config_from_checkpoint(meta)
    policy = resolve_context_policy(config, meta, validation_mode=True, candidate_max_len=length)
    item.update(configured="PASS", phase="loaded")
    if ctx.device == "cpu" and length > 4096:
        raise MemoryError("CPU probe limited to 4096 positions, request a GPU profile")
    model, tok, metadata = load(ctx)
    item.update(loaded="PASS", checkpoint_id=metadata["checkpoint_id"], backend=model.attention_backend,
                phase="computed")
    policy.check_sequence_len(length, model=model)
    model.context_policy = policy
    gen = LocalGenerator(ctx, model, tok)
    short = [{"role": "user", "content": "只复制冒号后的文本：青松42"}]

    def control():
        answer = gen.tokens(gen.render(short), min(ctx.max_new_tokens, 24))
        return dict(completion=answer["completion"], finish=answer["finish_reason"],
                    correct=answer["completion"] == "青松42" and answer["finish_reason"] == "eos")

    item["phase"] = "short_before_status"
    item["short_before"] = control()
    item["phase"] = "computed"
    ids = physical(ctx, model, length, item)
    item["phase"] = "inferred"
    comprehension(ctx, gen, length, item)
    item["phase"] = "short_after_status"
    item["short_after"] = control()
    if ctx.context_update:
        item["phase"] = "trained"
        if length > model.config.sequence_len:
            item["trained"] = "BLOCKED"
            item["reason"] = "Training length exceeds checkpoint training policy"
        else:
            item["update"] = update(model, ids)
            item["trained"] = "PASS"
            item["phase"] = "short_after_update_status"
            item["short_after_update"] = control()
    degraded = item["short_before"]["correct"] and any(
        not item[k]["correct"] for k in ("short_after", "short_after_update") if k in item)
    item["short_regression"] = degraded
    if degraded or item["short_after"] != item["short_before"] or item["understood"] == "FAIL":
        return "FAIL"
    if item["trained"] == "BLOCKED":
        return "BLOCKED"
    return "PASS" if all(item[k] == "PASS" for k in AXES) and item["short_before"]["correct"] else "PARTIAL"


def run(ctx):
    import torch
    rows = []
    for length in ctx.contexts:
        item = dict.fromkeys((*AXES, "kv"), "NOT VERIFIED")
        item.update(length=length, phase="configured")
        if ctx.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            item["status"] = probe(ctx, length, item)
        except (MemoryError, FileNotFoundError, torch.cuda.OutOfMemoryError) as exc:
            item.update(status="BLOCKED", reason=str(exc))
            item[item["phase"]] = "BLOCKED"
        except (ValueError, RuntimeError, AssertionError) as exc:
            item.update(status="FAIL", reason=str(exc))
            item[item["phase"]] = "FAIL"
        item.pop("phase")
        if ctx.device == "cuda":
            item["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        rows.append(item)
        save(ctx.output / "contexts.json", {"lengths": rows})
        gc.collect()
        if item["status"] in ("FAIL", "BLOCKED") and not ctx.continue_on_error:
            break
    return dict(status=overall(rows), lengths=rows, requested=ctx.contexts,
                metrics={k: sum(r[k] == "PASS" for r in rows) for k in AXES},
                reason="Per-length capacity and scoring in contexts.json")


def native(ctx):
    from scripts.probe_native_context import probe as native_probe
    rows = []
    if ctx.dtype != ("bf16" if ctx.device == "cuda" else "fp32"):
        return dict(status="BLOCKED", metrics={}, reason="Native probe supports CPU FP32 or CUDA BF16")
    with (ctx.output / "native.jsonl").open("x") as stream:
        for length in ctx.contexts:
            result = native_probe(length, ctx.device, ctx.seed)
            stream.write(encode(result) + "\n")
            stream.flush()
            rows.append(result)
    return dict(status="PASS", metrics={"synthetic_updates": len(rows)}, reason="Synthetic native updates only")
