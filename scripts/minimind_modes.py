"""Evaluate direct and stepwise short answers using each model's native prompt."""

import argparse
from collections import defaultdict
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter
import unicodedata

import torch

from eval.fixed_scoring import collect_generation
from nanochat.agent.inference import fingerprint, report_file
from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from nanochat.engine import Engine
from nanochat.reasoning.protocol import condition_prompt, parse_completion
from scripts.minimind_eval import _completion_prefix, _official_greedy, load_baseline


def cases():
    rng = random.Random(30604188)
    for index in range(8):
        a, b, c = rng.randint(11, 49), rng.randint(5, 23), rng.randint(3, 9)
        prompt = f"仓库原有{a}本书，今天又收进{b}箱，每箱{c}本。现在书有多少本？请用阿拉伯数字给出结果。"
        yield f"arithmetic-{index}", "arithmetic", prompt, str(a + b * c)
    names = (("杨柏", "陆泽", "胡晴"), ("田佳", "彭菁", "蒋群"),
             ("陈榕", "冯洁", "柴程"), ("罗映", "施顺", "孔硕"))
    for index, (first, middle, last) in enumerate(names):
        prompt = f"{middle}比{last}晚到，{first}又比{middle}晚到。三个人谁第一个到？写出姓名。"
        yield f"deduction-{index}", "deduction", prompt, last
    for index, word in enumerate(("柳七墨", "岚三铃", "浮九瑶", "岸五贝")):
        yield f"copy-{index}", "instruction", f"按原样复述下方唯一的口令，不要添字符。\n口令：{word}", word
    facts = (("太阳系八大行星中体积最大的是哪一颗？", "木星"), ("人体用来泵血的器官名称是？", "心脏"),
             ("长江最后汇入哪个海？", "东海"), ("正方形有几条对称轴？请写阿拉伯数字。", "4"))
    for index, (question, answer) in enumerate(facts):
        yield f"facts-{index}", "facts", question, answer


def _exact(text, expected):
    text = unicodedata.normalize("NFKC", text).strip().strip("。.!！：:、，, \u3000")
    text = re.sub(r"^(?:答案(?:是|为)?[:：]?\s*|一共\s*)", "", text)
    if expected.isdigit():
        text = re.sub(r"[本条个](?:书)?$", "", text).strip()
    return text == expected


def _official_answer(text, mode):
    text = text.strip()
    if mode == "direct":
        return text, bool(text and "<think>" not in text and "</think>" not in text)
    # The official thinking template already ends in the opening <think> tag.
    reasoning, separator, answer = text.partition("</think>")
    reasoning = reasoning.removeprefix("<think>").strip()
    answer = answer.strip()
    valid = bool(separator and reasoning and answer and "<think>" not in reasoning
                 and "<think>" not in answer and "</think>" not in answer)
    return answer, valid


def score_completion(text, expected, mode, finish, *, official):
    if official:
        answer, valid = _official_answer(text, mode)
    else:
        parsed = parse_completion(text, mode)
        answer, valid = parsed.content, parsed.format_valid
    if mode == "direct":
        valid = valid and len(answer.splitlines()) == 1
    valid = valid and "\ufffd" not in text
    exact = _exact(answer, expected)
    complete = valid and finish == "eos"
    return dict(final_answer=answer, format_valid=valid, format_complete=complete,
                answer_exact=exact, strict_success=complete and exact)


@torch.inference_mode()
def evaluate(model, tokenizer, device, capacity, max_tokens, *, official):
    engine = None if official else Engine(model, tokenizer)
    rows = []
    suite = list(cases())
    for case_id, task, prompt, expected in suite:
        for mode in ("direct", "steps"):
            text = prompt if official else condition_prompt(prompt, mode)
            messages = [{"role": "user", "content": text}]
            if official:
                prefix = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    open_thinking=mode == "steps", return_tensors="pt",
                ).to(device)
                prompt_tokens = prefix.shape[-1]
            else:
                prefix = _completion_prefix(tokenizer, messages)
                prompt_tokens = len(prefix)
            if prompt_tokens + max_tokens > capacity:
                raise ValueError(f"{case_id}/{mode} exceeds the context and output budget")
            started = perf_counter()
            if official:
                tokens, finish = _official_greedy(model, tokenizer, prefix, max_tokens)
                visible = tokens[:-1] if finish == "eos" else tokens
                text = tokenizer.decode(visible, skip_special_tokens=False)
                sampled_tokens, visible_tokens = len(tokens), len(visible)
            else:
                result = collect_generation(engine, prefix, tokenizer, max_tokens=max_tokens, enable_tools=False)
                text, finish = result["completion"], result["finish_reason"]
                sampled_tokens, visible_tokens = result["sampled_tokens"], result["visible_output_tokens"]
            elapsed = perf_counter() - started
            grade = score_completion(text, expected, mode, finish, official=official)
            rows.append(dict(id=case_id, task=task, mode=mode, prompt=prompt, expected=expected, text=text,
                             finish=finish, prompt_tokens=prompt_tokens, sampled_tokens=sampled_tokens,
                             visible_tokens=visible_tokens, wall_seconds=elapsed, **grade))

    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)
        groups[f'{row["mode"]}/{row["task"]}'].append(row)
    summary = {
        name: dict(
            n=len(items),
            **{field: sum(row[field] for row in items)
               for field in ("format_valid", "format_complete", "answer_exact", "strict_success")},
            eos_stop=sum(row["finish"] == "eos" for row in items),
            length_stop=sum(row["finish"] == "length" for row in items),
            median_sampled_tokens=median(row["sampled_tokens"] for row in items),
            median_wall_seconds=median(row["wall_seconds"] for row in items),
        )
        for name, items in groups.items()
    }
    return dict(suite_sha256=fingerprint(suite), summary=summary, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("native", "zero", "full"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--baseline-weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--context", type=int, default=768)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    official = args.model != "native"
    if args.output.exists() or min(args.max_tokens, args.context, args.threads) < 1:
        parser.error("Use a new output path and positive context, output and thread limits")
    if official and (args.checkpoint is not None or args.step is not None):
        parser.error("--checkpoint and --step apply only to native evaluation")
    if not official and (args.checkpoint is None or args.step is None or args.step < 0
                         or args.baseline_dir is not None or args.baseline_weights is not None):
        parser.error("Native evaluation requires --checkpoint and a nonnegative --step")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if official:
        model, tokenizer, meta = load_baseline(args.model, args.baseline_dir, args.baseline_weights, device)
        limit = model.config.max_position_embeddings
    else:
        precision = resolve_precision_policy(device, "float32", strict_fp32=True)
        model, tokenizer, meta = build_model(args.checkpoint, args.step, device, "eval",
                                             attention_backend="sdpa", precision_policy=precision)
        meta = dict(checkpoint_id=meta["checkpoint_id"], step=args.step, tokenizer_sha256=meta["tokenizer"]["sha256"])
        limit = model.context_policy.runtime_max_len
    capacity = min(args.context, limit)
    report = evaluate(model, tokenizer, device, capacity, args.max_tokens, official=official)
    with report_file(args.output) as save:
        save(dict(protocol="minimind-modes-v2", model=args.model, device=str(device), dtype="float32",
                  context=capacity, max_new_tokens=args.max_tokens, model_meta=meta, **report))


if __name__ == "__main__":
    main()
