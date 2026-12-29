"""Generate fixed Chinese continuations from a frozen BASE checkpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from nanochat.checkpoint_manager import load_model_from_dir


PROMPTS = (
    ("daily", "今天下班以后，我想去公园走走。"),
    ("dialogue", "甲：你明天有时间吗？\n乙：有，怎么了？\n甲："),
    ("multiturn", "甲：这本书你看完了吗？\n乙：还没有，只看到第三章。\n甲：你觉得前面怎么样？\n乙："),
    ("punctuation", "他说：“先别着急，我们再想一想。”随后，"),
    ("mixed", "今天的会议在 Room 203，主题是 AI 与教育。主持人说："),
    ("date", "2026 年 12 月 29 日，天气晴。上午 9 点，"),
    ("long", "清晨的街道还很安静，面包店刚刚开门。店员把新出炉的面包摆到橱窗里，行人闻到香气后放慢了脚步。一位老人拿着报纸走进店里，向店员问好。他们聊起附近新修的公园，也聊起雨后变得清澈的小河。窗外的阳光逐渐照亮路面，骑自行车的学生经过门口，向里面挥了挥手。老人选好早餐，坐在靠窗的位置继续读报。店员整理好货架，又开始准备中午要用的面团。就在这时，门铃再次响了起来。"),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.max_new_tokens < 1 or args.step < 0:
        parser.error("step and max new tokens must be positive")
    model, tokenizer, _ = load_model_from_dir(
        args.checkpoint_root, torch.device(args.device), "eval", model_tag=args.model_tag,
        step=args.step, attention_backend=args.attention_backend,
    )
    bos_id = tokenizer.get_bos_token_id()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for index, (category, prompt) in enumerate(PROMPTS):
            input_ids = tokenizer.encode(prompt, prepend=bos_id)
            started = perf_counter()
            output_ids = []
            finish_reason = "max_new_tokens"
            for token in model.generate(input_ids, args.max_new_tokens, temperature=args.temperature,
                                        top_k=args.top_k, seed=args.seed + index):
                if token == bos_id:
                    finish_reason = "document_boundary"
                    break
                output_ids.append(token)
            text = tokenizer.decode(output_ids)
            row = {
                "category": category, "prompt": prompt, "input_ids": input_ids,
                "output_ids": output_ids, "output": text, "seed": args.seed + index,
                "temperature": args.temperature, "top_k": args.top_k,
                "max_new_tokens": args.max_new_tokens, "finish_reason": finish_reason,
                "seconds": perf_counter() - started,
                "token_ids_valid": all(0 <= token < tokenizer.get_vocab_size() for token in output_ids),
                "has_replacement_character": "\ufffd" in text,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{category}: {finish_reason}, {len(output_ids)} tokens")


if __name__ == "__main__":
    main()
