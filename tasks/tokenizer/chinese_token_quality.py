"""Supplement tok_eval with Chinese vocabulary and split-utilization diagnostics."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import regex

from nanochat.tokenizer.tokenizer import TOKENIZER_ADDED_TOKENS, load_tokenizer_from_dir
from tasks.tokenizer.tok_eval import EvalText, evaluate_text

PROBES = {
    "chinese_terms": "人工智能 机器学习 深度学习 自然语言处理 神经网络 注意力机制 梯度下降 上下文 多轮对话 语言模型 分词器 数据库 天气预报 中华人民共和国".split(),
    "chinese_names_places": ["张伟", "司马迁", "𠮷野家", "龘", "上海", "哈尔滨"],
    "mixed_chat": ["好的", "马上来", "松弛感", "AI助手", "PyTorch训练"],
    "digits": "123456789 202612071523 2026-12-07 3.1415926 358+467 2**10 x=123 00123456789 -123.45 １２３４５".split(),
    "code": ["print(x)", "const x = 1;", "fn main() {}", '{"a": 1}', "SELECT * FROM t;", "<div>Hi</div>", "# Heading"],
}
HAN = regex.compile(r"\p{Script=Han}+")


def _measure(tokenizer, text):
    tokens = tokenizer.encode_ordinary(text)
    data = b"".join(tokenizer.decode_single_token_bytes(token) for token in tokens)
    if data != text.encode():
        raise ValueError("Tokenizer changed the input bytes")
    return tokens


def _counts(tokenizer, path):
    counts = Counter()
    chars = utf8_bytes = documents = 0
    lengths = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            text = " ".join(json.loads(line))
            counts.update(_measure(tokenizer, text))
            lengths[len(text)] += 1
            chars += len(text)
            utf8_bytes += len(text.encode())
            documents += 1
    percentiles = {}
    cumulative = 0
    for length, count in sorted(lengths.items()):
        cumulative += count
        for pct in (50, 90, 99):
            if cumulative * 100 >= pct * documents:
                percentiles.setdefault(pct, length)
    return counts, {"documents": documents, "characters": chars, "utf8_bytes": utf8_bytes,
                    "characters_per_document": chars / max(documents, 1), "length_percentiles": percentiles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--train-lccc", required=True, type=Path)
    parser.add_argument("--validation-lccc", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.train_lccc.samefile(args.validation_lccc):
        parser.error("train and validation must be independent inputs")
    tokenizer, _ = load_tokenizer_from_dir(args.tokenizer_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quality = {}
    for group, texts in PROBES.items():
        quality[group] = []
        for text in texts:
            metrics = evaluate_text(tokenizer, EvalText(text, group, text))
            metrics["one_token"] = len(_measure(tokenizer, text)) == 1
            quality[group].append(metrics)

    train, train_stats = _counts(tokenizer, args.train_lccc)
    val, val_stats = _counts(tokenizer, args.validation_lccc)
    han_lengths = Counter()
    fragments = 0
    for rank, count in val.items():
        raw = tokenizer.decode_single_token_bytes(rank)
        try:
            decoded = raw.decode()
        except UnicodeDecodeError:
            fragments += count
            continue
        han_text = decoded.lstrip(" ")
        if HAN.fullmatch(han_text):
            han_lengths[min(len(han_text), 3)] += count
    total = max(val.total(), 1)
    quality["validation_summary"] = {
        "documents": val_stats["documents"], "tokens": val.total(),
        "chars_per_token": val_stats["characters"] / total,
        "single_han_token_share": han_lengths[1] / total,
        "double_han_token_share": han_lengths[2] / total,
        "three_or_more_han_token_share": han_lengths[3] / total,
        "utf8_fragment_share": fragments / total,
        "base_byte_token_share": sum(count for rank, count in val.items() if rank < 256) / total,
    }
    ordinary_ranks = tokenizer.get_vocab_size() - len(TOKENIZER_ADDED_TOKENS)
    utilization = {
        "train": train_stats, "validation": val_stats,
        "ordinary_ranks": ordinary_ranks, "ranks_seen_train": len(train), "ranks_seen_validation": len(val),
        "ranks_unseen_validation": ordinary_ranks - len(val), "ranks_seen_both": len(train.keys() & val.keys()),
        "rank_counts": [{"rank": rank, "train": train[rank], "validation": val[rank]}
                        for rank in range(ordinary_ranks)],
    }
    for name, payload in (("chinese_quality", quality), ("vocab_utilization", utilization)):
        with (args.output_dir / f"{name}.json").open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
