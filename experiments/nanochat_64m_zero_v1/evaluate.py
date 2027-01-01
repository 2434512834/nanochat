"""Reload a completed native checkpoint and record its raw generations."""

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import torch

from eval.fixed_scoring import collect_generation
from nanochat.checkpoint_manager import build_model
from nanochat.engine import Engine
from scripts.minimind_eval import _completion_prefix


BASE = ("人工智能是一种", "中国的首都是", "春天到了，天气", "计算机科学主要研究", "如果明天下雨",
        "The capital of China is", "Machine learning is")
SFT = ("你好，请介绍一下自己。", "你能做什么？", "中国的首都是哪里？", "一年有多少个月？", "为什么天空是蓝色的？",
       "什么是人工智能？", "请解释机器学习。", "请用一句话介绍太阳。", "请列出三种水果。", "请写一句关于春天的话。",
       "1+1等于多少？", "12+23等于多少？", "9乘以8等于多少？", "苹果和香蕉有什么区别？", "请将你好翻译成英文。",
       "What is artificial intelligence?", "What is the capital of China?")


def main(work, stage, checkpoint, step):
    model, tokenizer, meta = build_model(checkpoint, step, torch.device("cuda"), "eval", attention_backend="sdpa")
    admission = json.loads((work / "admission.json").read_bytes())
    if (meta["tokenizer"]["sha256"] != admission["tokenizer_sha256"] or model.config.sequence_len != 768
            or sum(p.numel() for p in model.parameters()) != admission["parameters"]
            or not all(bool(torch.isfinite(p).all()) for p in model.parameters())):
        raise ValueError("Checkpoint tokenizer, architecture or weight integrity check failed")
    engine = Engine(model, tokenizer)
    rows = []
    if stage == "base":
        for text in BASE:
            ids = tokenizer.encode(text, prepend=tokenizer.get_bos_token_id())
            rows.append((text, ids))
    else:
        for text in SFT:
            rows.append((text, _completion_prefix(tokenizer, [{"role": "user", "content": text}])))
        for line in Path("eval/fixtures/minimind_dialogue.jsonl").read_text(encoding="utf-8").splitlines():
            sample = json.loads(line)
            rows.append((sample, _completion_prefix(tokenizer, sample["messages"])))
    cases = [(prompt, tokens, 0.0) for prompt, tokens in rows]
    if stage == "sft":
        cases += [(prompt, tokens, 0.7) for prompt, tokens in rows[:4]]
    results = []
    torch.cuda.reset_peak_memory_stats()
    for prompt, tokens, temperature in cases:
        start = time.monotonic()
        result = collect_generation(engine, tokens, tokenizer, max_tokens=64, enable_tools=False,
                                    temperature=temperature, top_k=32 if temperature else None)
        elapsed = time.monotonic() - start
        results.append(dict(prompt=prompt, temperature=temperature, seconds=elapsed,
                            tokens_per_second=result["generated_tokens"] / max(elapsed, 1e-6), **result))
    reasons = Counter(result["finish_reason"] for result in results)
    with (work / f"{stage}-generations.json").open("x", encoding="utf8") as stream:
        json.dump(dict(step=step, checkpoint=meta["checkpoint_id"], finish_reasons=reasons,
                       peak_gpu_bytes=torch.cuda.max_memory_allocated(), samples=results),
                  stream, ensure_ascii=False, indent=2)
    if stage == "base":
        coherent = sum(bool(row["completion"].strip()) and "�" not in row["completion"] for row in results)
        if coherent < math.ceil(len(results) / 2):
            raise ValueError("Most Base prompts returned no text or invalid UTF-8")
    else:
        from scripts.verify_minimind_64m import verify_tool_inference

        tools = verify_tool_inference(checkpoint, "cuda")
        with (work / "sft-tool-cases.json").open("x", encoding="utf8") as stream:
            json.dump(tools, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
