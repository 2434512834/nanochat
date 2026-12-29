"""Compare five tokenizers on paired Train samples and independent manual gold."""

import argparse
import json
import re
import time
from importlib.metadata import version
from pathlib import Path

from eval.tokenizer_metrics import GOLD_DEFAULT, boundaries, gold, speed, underfill_reason
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from scripts.tok_train import _sampled_report, sample_stats, sampling_inputs, text_iterator


ARMS = (("A", 8192, "bpe"), ("B", 8192, "jieba"), ("C", 32768, "bpe"),
        ("D", 32768, "jieba"), ("E", 32768, "character"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=GOLD_DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-chars", type=int, default=250_000)
    parser.add_argument("--doc-cap", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed-repeats", type=int, default=200)
    args = parser.parse_args(argv)
    if min(args.max_chars, args.doc_cap, args.speed_repeats) < 1 or args.output.exists():
        parser.error("Require positive sample and speed budgets and a new output path")
    labels, gold_sha = gold(args.gold)
    paths, _, inputs = sampling_inputs([args.dataset_path])
    stats = sample_stats()
    corpus = list(text_iterator(paths, None, stats, seed=args.seed, doc_cap=args.doc_cap,
                                max_chars=args.max_chars, quota_field="source_id"))
    if not corpus:
        raise ValueError("No Train text sampled")
    nonempty = [row["text"] for row in labels["samples"] if row["text"]]
    gold_pattern = re.compile("|".join(map(re.escape, nonempty))) if nonempty else None
    if gold_pattern is not None and any(gold_pattern.search(doc) for doc in corpus):
        raise ValueError("Gold sample appears as a complete text or substring in the sampled Train corpus")
    report = {"source": str(args.dataset_path.resolve()), "source_identity": inputs,
              "train": _sampled_report(stats), "sampled_text_stream_sha256": stats["stream_digest"].hexdigest(),
              "seed": args.seed, "doc_cap": args.doc_cap,
              "gold_sha256": gold_sha, "annotation_standard": labels["annotation_standard"],
              "gold_samples": len(labels["samples"]), "gold_substrings_in_train": 0,
              "train_han_share": stats["han_characters"] / stats["characters"],
              "versions": {name: version(name) for name in ("jieba", "rustbpe", "tiktoken", "regex")},
              "arms": {}}
    for name, size, mode in ARMS:
        started = time.perf_counter()
        tok = RustBPETokenizer.train_from_iterator(iter(corpus), size, mode=mode)
        fit = time.perf_counter() - started
        result = boundaries(tok, labels["samples"])
        cases = []
        for example in labels["samples"]:
            ids = tok.encode(example["text"])
            cases.append({**example, "token_display": [tok.id_to_token(i) for i in ids], "token_ids": ids})
        first = cases[0]
        report["arms"][name] = {"target_vocab_size": size, "actual_vocab_size": tok.get_vocab_size(),
                                "vocabulary_underfilled": tok.get_vocab_size() < size,
                                "vocabulary_fill_rate": tok.get_vocab_size() / size,
                                "underfill_reason": underfill_reason(mode) if tok.get_vocab_size() < size else None,
                                "mode": mode, "snapshot_sha256": tokenizer_sha256(tok),
                                "special_token_registry_version": tok.registry_version,
                                "training_seconds": fit,
                                "first_gold_example": {"text": first["text"], "gold_words": first["words"],
                                                       "token_display": first["token_display"], "token_ids": first["token_ids"]},
                                "examples": cases,
                                **result, **speed(tok, labels["samples"], args.speed_repeats)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
