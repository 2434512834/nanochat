"""Small paired A-E tokenizer comparison on one sampled Train stream and independent manual gold."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import regex

from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from scripts.tok_train import _sampled_report, sample_stats, sampling_inputs, text_iterator


HAN = regex.compile(r"\p{Han}\Z")
ARMS = (("A", 8192, "default"), ("B", 8192, "jieba-v2"),
        ("C", 32768, "default"), ("D", 32768, "jieba-v2"),
        ("E", 32768, "character"))


def gold(path):
    payload = Path(path).read_bytes()
    data = json.loads(payload)
    if not isinstance(data.get("annotation_standard"), str) or not data["annotation_standard"]:
        raise ValueError("Gold file needs an annotation standard")
    samples = data.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Gold file needs samples")
    for row in samples:
        if (not isinstance(row.get("text"), str) or not isinstance(row.get("words"), list)
                or not all(isinstance(word, str) and word for word in row["words"])
                or "".join(row["words"]) != row["text"]):
            raise ValueError("Gold words must concatenate to the original text")
    return data, hashlib.sha256(payload).hexdigest()


def boundaries(tok, samples):
    correct = predicted = reference = merged = split_inside = han_chars = whole = whole_hit = total_tokens = total_bytes = 0
    roundtrips = 0
    tokens_touching_han = 0
    for row in samples:
        text, words = row["text"], row["words"]
        ids = tok.encode(text)
        if tok.encode([text], num_threads=2) != [ids]:
            raise ValueError("Batch IDs differ from single-text IDs")
        raw = text.encode("utf-8")
        if (tok.decode(ids) != text or "".join(tok.decode_stream(ids)) != text
                or b"".join(tok.decode_single_token_bytes(i) for i in ids) != raw):
            raise ValueError("Tokenizer did not losslessly restore a gold example")
        roundtrips += 1
        offsets = [0]
        for char in text:
            offsets.append(offsets[-1] + len(char.encode("utf-8")))
        chinese_positions = {offsets[i] for i in range(1, len(text))
                             if HAN.fullmatch(text[i - 1]) and HAN.fullmatch(text[i])}
        ends = {0}
        token_ranges = []
        cursor = 0
        for token_id in ids:
            end = cursor + len(tok.decode_single_token_bytes(token_id))
            token_ranges.append((cursor, end))
            ends.add(end)
            cursor = end
        if cursor != len(raw):
            raise ValueError("Token bytes do not cover the example")
        target = set()
        word_start = 0
        for word in words:
            word_end = word_start + len(word.encode("utf-8"))
            if word_end in chinese_positions:
                target.add(word_end)
            if word and all(HAN.fullmatch(char) for char in word):
                whole += 1
                whole_hit += (word_start, word_end) in token_ranges
            word_start = word_end
        actual = ends & chinese_positions
        correct += len(actual & target)
        predicted += len(actual)
        reference += len(target)
        merged += len(target - actual)
        for i, char in enumerate(text):
            if not HAN.fullmatch(char):
                continue
            han_chars += 1
            split_inside += any(offsets[i] < end < offsets[i + 1] for end in ends)
        tokens_touching_han += sum(any(HAN.fullmatch(text[i]) and start < offsets[i + 1] and end > offsets[i]
                                       for i in range(len(text))) for start, end in token_ranges)
        total_tokens += len(ids)
        total_bytes += len(raw)
    precision = correct / predicted if predicted else None
    recall = correct / reference if reference else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall and precision else 0.0
    return {
        "boundary_precision": precision, "boundary_recall": recall, "boundary_f1": f1,
        "cross_word_merge_rate": merged / reference if reference else None,
        "han_internal_split_rate": split_inside / han_chars if han_chars else None,
        "whole_han_word_single_token_rate": whole_hit / whole if whole else None,
        "tokens_per_han_character": tokens_touching_han / han_chars if han_chars else None,
        "utf8_bytes_per_token": total_bytes / total_tokens if total_tokens else None,
        "roundtrip_success_rate": roundtrips / len(samples),
        "counts": {"gold_boundaries": reference, "predicted_boundaries": predicted,
                   "correct_boundaries": correct, "han_characters": han_chars,
                   "han_words": whole, "tokens": total_tokens, "utf8_bytes": total_bytes},
    }


def speed(tok, samples, repeats):
    texts = [row["text"] for row in samples] * repeats
    start = time.perf_counter()
    encoded = tok.encode(texts, num_threads=1)
    middle = time.perf_counter()
    decoded = [tok.decode(ids) for ids in encoded]
    end = time.perf_counter()
    if decoded != texts:
        raise ValueError("Timed decode changed text")
    count = sum(map(len, encoded))
    return {"encode_tokens_per_second": count / (middle - start),
            "decode_tokens_per_second": count / (end - middle)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/tokenizer_zh_gold.json"))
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
    if set(corpus) & {row["text"] for row in labels["samples"]}:
        raise ValueError("Gold sample appears verbatim in the training corpus")
    report = {"source": str(args.dataset_path.resolve()), "source_identity": inputs,
              "train": _sampled_report(stats), "sampled_text_stream_sha256": stats["stream_digest"].hexdigest(),
              "seed": args.seed, "doc_cap": args.doc_cap,
              "gold_sha256": gold_sha, "annotation_standard": labels["annotation_standard"],
              "gold_samples": len(labels["samples"]), "arms": {}}
    for name, size, mode in ARMS:
        started = time.perf_counter()
        tok = RustBPETokenizer.train_from_iterator(iter(corpus), size, jieba=mode == "jieba-v2",
                                                    character=mode == "character")
        fit = time.perf_counter() - started
        result = boundaries(tok, labels["samples"])
        first = labels["samples"][0]
        first_ids = tok.encode(first["text"])
        report["arms"][name] = {"target_vocab_size": size, "actual_vocab_size": tok.get_vocab_size(),
                                "vocabulary_underfilled": tok.get_vocab_size() < size,
                                "mode": mode, "snapshot_sha256": tokenizer_sha256(tok),
                                "training_seconds": fit,
                                "first_gold_example": {"text": first["text"], "gold_words": first["words"],
                                                       "token_display": [tok.id_to_token(i) for i in first_ids],
                                                       "token_ids": first_ids},
                                **result, **speed(tok, labels["samples"], args.speed_repeats)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
