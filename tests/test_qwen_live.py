"""Offline integration suite. Run with python -m scripts.qwen_regression."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

import pytest
import torch

from scripts.qwen_eval_cases import prompts, score_answers
from scripts.qwen_quant_check import batches, evaluate, load, similarity

OUT = os.getenv("QWEN_REGRESSION_DIR")
pytestmark = pytest.mark.skipif(not OUT, reason="opt in with scripts.qwen_regression")
MODES = ("bf16:none", "fp8:none", "fp8-row:none", "fp8-row:edges", "int8:none",
         "nf4:none", "nf4:attention-edges", "fp4:none", "fp4:attention-edges",
         "nf4:auto", "fp4:auto", "fp8-row:auto")


def record(name, data):
    (Path(OUT) / (name + ".json")).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True, padding_side="left")


@pytest.fixture(scope="module")
def corpus(tokenizer):
    return batches(Path(os.environ["QWEN_REGRESSION_DATA"]) / "LCCC-base_test.json", tokenizer, 128)


@pytest.fixture(autouse=True)
def cleanup():
    yield
    gc.collect()
    torch.cuda.empty_cache()


def test_cpt_tokens(tokenizer):
    from nanochat.training_routes.encoding import encode_row
    text = "一只小猫坐在窗边。" * 10
    chunks = list(encode_row({"text": text}, "cpt", tokenizer, 16))
    assert len(chunks) > 1
    assert chunks[0][0][0][0] == tokenizer.convert_tokens_to_ids("<|endoftext|>")
    windows = list(encode_row({"text": text}, "cpt", tokenizer, 16, stride_overlap=4))
    assert all(y[:4] == [-100] * 4 for ((_, y),) in windows[1:])
    assert [t for ((_, y),) in windows for t in y if t != -100] == tokenizer.encode(text, add_special_tokens=False)
    assert [t for ((_, y),) in chunks for t in y] == tokenizer.encode(text, add_special_tokens=False)
    for ((_, prev),), ((x, _),) in zip(chunks, chunks[1:]):
        assert x[0] == prev[-1]


def test_dpo_masks_history(tokenizer):
    from nanochat.training_routes.encoding import encode_row
    history = [dict(role="user", content="先回复收到。"), dict(role="assistant", content="收到"),
               dict(role="user", content="中国的首都？")]
    pair, = encode_row(dict(prompt=history, chosen="北京", rejected="上海"), "dpo", tokenizer, 256)
    prefix = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    for (x, labels), answer in zip(pair, ["北京", "上海"], strict=True):
        reply = tokenizer.encode(answer, add_special_tokens=False)
        assert x == prefix + reply
        assert labels == [-100] * (len(prefix) - 1) + reply + [tokenizer.eos_token_id]
        assert labels[0] == -100
        active = [v for v in labels if v != -100]
        assert tokenizer.decode(active, skip_special_tokens=True).strip() == answer
    with pytest.raises(ValueError, match="exceeds"):
        list(encode_row(dict(prompt=history, chosen="北京", rejected="上海"), "dpo", tokenizer, len(prefix)))
    with pytest.raises(ValueError, match="control token"):
        list(encode_row(dict(prompt=history, chosen="北京" + tokenizer.eos_token, rejected="上海"), "dpo", tokenizer, 256))


def test_teacher_generation(tokenizer):
    from scripts.kd_generate import InvalidAnswer, generate
    model = load("bf16")
    counter = {"generated": 0}
    answer = generate(model, tokenizer, "中国首都是哪里？只写地名。", 32, token_counter=counter)
    assert "北京" in answer and 0 < counter["generated"] <= 32
    assert not any(t in answer for t in tokenizer.all_special_tokens)
    assert counter["generated"] == len(tokenizer.encode(answer, add_special_tokens=False)) + 1
    with pytest.raises(InvalidAnswer, match="no room"):
        generate(model, tokenizer, "你好", 1, token_counter=counter)
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    samples = [generate(model, tokenizer, "中国首都是哪里？只写地名。", 32, temperature=0.2, seed=71)
               for _ in range(2)]
    assert samples[0] == samples[1]
    assert torch.equal(cpu, torch.get_rng_state())
    assert torch.equal(cuda, torch.cuda.get_rng_state())


@pytest.mark.parametrize("mode", ["bf16", "fp8"])
def test_kd_updates(mode, tmp_path):
    from scripts.qwen_train import main
    data = Path(os.environ["QWEN_REGRESSION_DATA"])
    # The short regression only requires valid/test. Use a disposable training fixture.
    (tmp_path / "LCCC-base_train.json").write_text(
        json.dumps([["中国首都是哪里？", "北京。"]] * 100), encoding="utf-8")
    (tmp_path / "LCCC-base_valid.json").symlink_to(data / "LCCC-base_valid.json")
    main(["--data", str(tmp_path), "--output", str(tmp_path / "run"), "--mode", mode,
          "--kd-teacher", "Qwen/Qwen3-0.6B", "--kd-warmup", "2",
          "--train-batches", "2", "--steps", "3", "--benchmark"])
    rows = [json.loads(line) for line in (tmp_path / "run/metrics-0.jsonl").read_text().splitlines()]
    record("kd-" + mode, rows)
    assert [r["lr"] for r in rows] == [5e-7, 1e-6, 1e-6]
    assert all(r["norm"] > 0 and math.isfinite(r["kl"]) for r in rows)


@pytest.mark.parametrize("tag", MODES)
@torch.no_grad()
def test_quality(tag, tokenizer, corpus):
    from nanochat.qwen_inference import prepare_inference
    mode, policy = tag.split(":")
    # Failed tests can retain tensors via pytest's traceback until the next GC.
    gc.collect()
    before = torch.cuda.memory_allocated()
    report = {}
    ids = None
    if policy == "auto":
        ids = batches(Path(os.environ["QWEN_REGRESSION_DATA"]) / "LCCC-base_valid.json", tokenizer, 4).view(1, -1)
    model = prepare_inference(load("bf16"), mode, keep_bf16=policy, calibration_ids=ids, report=report)
    if policy == "auto":
        assert len(report) == 196
        for name, row in report.items():
            assert row["bf16"] == (row["error"] > 0.10)
            assert (type(model.model.get_submodule(name)) is torch.nn.Linear) == row["bf16"]
        record("calibration-" + mode, report)
    del ids
    resident = torch.cuda.memory_allocated() - before
    assert resident > 0
    ppl = evaluate(model, corpus)
    assert math.isfinite(ppl) and ppl >= 1
    texts = [tokenizer.apply_chat_template([dict(role="user", content=q)], tokenize=False,
             add_generation_prompt=True, enable_thinking=False) for _, q, _ in prompts()]
    answers = []
    for i in range(0, len(texts), 8):
        batch = tokenizer(texts[i:i+8], padding=True, return_tensors="pt").to("cuda")
        y = model.generate(**batch, max_new_tokens=18, do_sample=False, temperature=None,
                           top_k=None, top_p=None, pad_token_id=tokenizer.pad_token_id)
        answers.extend(tokenizer.batch_decode(y[:, batch.input_ids.size(1):], skip_special_tokens=True))
    result = score_answers(answers)
    result.update(mode=mode, policy=policy, test_ppl=ppl, allocated_bytes=resident,
                  revision=model.config._commit_hash, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), data_hash=hashlib.sha256(corpus.cpu().numpy().tobytes()).hexdigest())
    record("quality-" + tag.replace(":", "-"), result)
    assert result["total"] == 96 and any(a.strip() for a in answers)


def _block_gradients(model, ids):
    # Freeze the projections. Differentiate through activations, including
    # the final block output before the model's last RMSNorm.
    states, handles = [], []

    def capture(module, args, result):
        state = result if torch.is_tensor(result) else result[0]
        state.retain_grad()
        states.append(state)

    try:
        for block in model.model.layers:
            handles.append(block.register_forward_hook(capture))
        embeddings = model.get_input_embeddings()(ids).detach().requires_grad_()
        model(inputs_embeds=embeddings, labels=ids, use_cache=False).loss.backward()
        assert len(states) == len(model.model.layers)
        return [(h.detach().cpu(), h.grad.cpu()) for h in states]
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("mode", ["nf4", "fp4"])
def test_projection_protection(mode, tokenizer, corpus):
    from nanochat.qwen_inference import prepare_inference
    ids = batches(Path(os.environ["QWEN_REGRESSION_DATA"]) / "LCCC-base_valid.json", tokenizer, 4).view(1, -1)
    base = load("bf16").requires_grad_(False)
    windows = corpus[:4].split(1)
    reference = [_block_gradients(base, x) for x in windows]
    del base
    metrics = {}
    for policy in ("none", "auto"):
        model = prepare_inference(load("bf16"), mode, keep_bf16=policy, calibration_ids=ids)
        model.requires_grad_(False)
        rows = []
        for index, (x, expected) in enumerate(zip(windows, reference, strict=True)):
            actual = _block_gradients(model, x)
            for layer, ((a, g), (b, h)) in enumerate(zip(expected, actual, strict=True)):
                rows.append(dict(window=index, layer=layer, relative_error=similarity(a, b)[1],
                                 grad_cosine=similarity(g, h)[0]))
        metrics[policy] = dict(rows=rows, error=median(r["relative_error"] for r in rows),
                               cosine=median(r["grad_cosine"] for r in rows))
        del model
    record("layers-" + mode, metrics)
    assert metrics["auto"]["cosine"] >= metrics["none"]["cosine"]
    assert metrics["auto"]["error"] <= metrics["none"]["error"]


@pytest.mark.parametrize("mode", ["bf16", "fp8", "fp8-row", "int8"])
def test_cache(mode, corpus):
    from scripts.qwen_inference_check import check
    ref = []
    if mode == "fp8":
        record("cache-dynamic", check("dynamic", corpus[:64], ref))
    result = check(mode, corpus[:64], ref)
    record("cache-" + mode, result)
    assert result["same_static"] and result["reset_ok"]


def test_grpo_replay(tmp_path):
    import subprocess
    import sys
    from safetensors.torch import load_file
    from nanochat.qwen_runtime import resolve_qwen, training_state
    from scripts.qwen_eval_cases import rollout_metrics
    steps = int(os.getenv("QWEN_REGRESSION_STEPS", "3"))
    split = steps - (5 if steps >= 100 else 1)
    run, replay = tmp_path / "policy", tmp_path / "replay"
    cmd = [sys.executable, "-m", "scripts.qwen_grpo", "--steps", str(steps)]
    subprocess.run([*cmd, "--save-every", str(split), "--output", run], check=True)
    subprocess.run([*cmd, "--save-every", "0", "--resume", run / f"step-{split}", "--output", replay], check=True)
    def rows(folder):
        return [json.loads(s) for s in (folder / "rollout.jsonl").read_text(encoding="utf-8").splitlines()]
    history = rows(run)
    record("grpo", rollout_metrics(history, steps))
    assert rows(replay) == history[split:]
    a, b = [folder / f"step-{steps}" for folder in (run, replay)]
    left, right = training_state(a), training_state(b)
    for key in ("optimizer", "workers", "next_attempt", "step"):
        torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
    torch.testing.assert_close(load_file(a / "adapter_model.safetensors"),
                               load_file(b / "adapter_model.safetensors"), atol=0, rtol=0)
    # Only mutate disposable checkpoints created under this test's tmp_path.
    for name in ("adapter_model.safetensors", "training.pt", "tokenizer.json"):
        path = a / name
        original = path.read_bytes()
        try:
            mutated = bytearray(original)
            mutated[len(mutated) // 2] ^= 1
            path.write_bytes(mutated)
            with pytest.raises(ValueError, match="integrity"):
                resolve_qwen(run, steps)
            assert resolve_qwen(run, None) == run / f"step-{split}"
        finally:
            path.write_bytes(original)
    assert resolve_qwen(run, None) == a


@torch.no_grad()
def test_cache_stress(tokenizer):
    from nanochat.qwen_inference import GreedyGraph
    from scripts.qwen_eval_cases import memory_growth
    graph = GreedyGraph(load("bf16"), 128)
    items = list(prompts())[:32]
    inputs = [tokenizer(q, return_tensors="pt").input_ids.cuda() for _, q, _ in items]
    expected = [graph.generate(x, 2, []) for x in inputs]
    x = inputs[0]
    for invalid, budget in [(x[:, :0], 2), (x[0], 2), (x.cpu(), 2), (x.float(), 2),
                            (x.repeat(2, 1), 2), (x, 0), (x, 128), (x, 1.5)]:
        with pytest.raises(ValueError):
            graph.generate(invalid, budget, [])
        assert graph.generate(x, 2, []) == expected[0]
    count = int(os.getenv("QWEN_STRESS_REQUESTS", "64"))
    samples = []
    for i in range(count):
        key = (17 * i + i // 32) % 32
        assert graph.generate(inputs[key], 2, []) == expected[key], i
        if (i + 1) % min(1000, max(1, count // 4)) == 0 or i in (0, count - 1):
            samples.append(dict(request=i + 1, allocated=torch.cuda.memory_allocated(),
                                inactive_split=torch.cuda.memory_stats()["inactive_split_bytes.all.current"],
                                reserved=torch.cuda.memory_reserved()))
    growth = memory_growth(samples)
    record("stress", dict(requests=count, samples=samples, growth=growth))
    assert "allocated" not in growth, growth


@torch.no_grad()
def test_long_retrieval(tokenizer):
    # Capability measurement: a wrong answer is recorded separately from a runtime failure.
    path = Path(os.environ["QWEN_REGRESSION_DATA"]) / "LCCC-base_valid.json"
    ids = batches(path, tokenizer, 256, device="cpu").flatten().tolist()
    ids = [t if t != tokenizer.eos_token_id else 198 for t in ids]
    m = load("bf16")
    rows = []
    start = tokenizer.encode("<|im_start|>user\n请从下文找出蓝鲸档案的验证码。\n")
    end = tokenizer.encode("\n蓝鲸档案的唯一验证码是什么？只输出六位数字。<|im_end|>\n"
                           "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    for size in (512, 8192, 16384, 32768):
        for depth in (10, 50, 90):
            code = str(100000 + (size * 13 + depth * 79) % 900000)
            needle = tokenizer.encode(f"\n重要记录：蓝鲸档案的唯一验证码是{code}。\n")
            fill = ids[:size - len(start) - len(end) - len(needle)]
            pos = len(fill) * depth // 100
            x = torch.tensor([start + fill[:pos] + needle + fill[pos:] + end], device="cuda")
            assert x.shape == (1, size)
            out = m.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                             temperature=None, top_k=None, top_p=None, max_new_tokens=10,
                             pad_token_id=tokenizer.pad_token_id)
            answer = tokenizer.decode(out[0, size:], skip_special_tokens=True).strip()
            rows.append(dict(size=size, depth=depth, expected=code, answer=answer, correct=answer == code))
            record("retrieval", dict(correct=sum(r["correct"] for r in rows), rows=rows))
