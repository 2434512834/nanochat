"""Paired CPU-only vocabulary experiment. No model, tokenizer or dataset is published."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
import unicodedata
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq

from data.parquet.quality import sha256_file as digest
from eval.tokenizer_metrics import underfill_reason
from nanochat.tokenizer import (
    RustBPETokenizer, SPECIAL_TOKEN_IDS_V1, TOKENIZER_MODES, native_split_pattern, tokenizer_behavior,
)
from scripts.tok_train import SAMPLED_TEXT_STREAM_PREFIX
from tasks.lccc import classify_lccc_turns


PROBES = {
    "chinese": ["今天天气不错，我们去江边散步吧。", "请帮我把下面这段话改得简短一些。", "青山遮不住，毕竟东流去。"],
    "mixed": ["请在 CPU 上跑 Python 3.12，路径是 /tmp/模型_v2。", "Don't stop！测试 API、C++ 和 GPT-4。", "上海Shanghai站开往 Beijing 的 G12"],
    "digits": ["00002468013579", "１２３４５６７８９０", "٣١٤١٥٩٢٦٥٣", "2026-12-24 08:01:05，价格 ¥1,234.50，误差±0.01%"],
    "punctuation": ["“真的吗？！”《春天》……——【注】", "¡Hola!?!:;\"'[](){}<>\\|/@#%", "中文，。！？、；：「」…—~"],
    "unicode": ["𠮷野家，龘，㐀，禰󠄀", "e\u0301|é|हिन्दी|العربية", "👩🏽‍💻👨‍👩‍👧‍👦🇨🇳🏳️‍🌈", "\x00\t\r\n \u3000\u200b\ufeff", "\ufffd"],
    "literal_controls": [f"中A7{symbol}。B" for symbol in SPECIAL_TOKEN_IDS_V1],
    "empty": [""],
}


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def sample(path, count, train_keys=None):
    """Deduplicate on normalized keys only. Raw strings always go to the tokenizer."""
    before = digest(path)
    stream = hashlib.sha256(SAMPLED_TEXT_STREAM_PREFIX)
    seen, texts, chats, skips = set(), [], [], Counter()
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=1024, columns=["text", "turns"], use_threads=False):
            for row in batch.to_pylist():
                text, turns = row["text"], row["turns"]
                decision = classify_lccc_turns(turns)
                if decision["status"] != "accepted" or "\n".join(turns) != text:
                    raise ValueError(f"Invalid or inconsistent LCCC text/turns in {path}")
                raw = key(text)
                complete = key("\n".join(turns[:decision["retained_turns"]]))
                if train_keys is not None and {raw, complete} & train_keys:
                    skips["train_overlap"] += 1
                    continue
                if raw in seen or (train_keys is not None and complete in seen):
                    skips["duplicate"] += 1
                    continue
                seen.add(raw)
                if train_keys is not None:
                    seen.add(complete)
                texts.append(text)
                chats.append({"messages": decision["messages"]})
                data = text.encode("utf-8")
                stream.update(len(data).to_bytes(8, "big"))
                stream.update(data)
                if len(texts) == count:
                    break
            if len(texts) == count:
                break
    if len(texts) != count or digest(path) != before:
        raise ValueError(f"Insufficient independent documents or changed source in {path}")
    if train_keys is None:
        seen.update(key("\n".join(m["content"] for m in c["messages"])) for c in chats)
    info = dict(path=str(path), sha256=before, sampled_text_stream_sha256=stream.hexdigest(),
                documents=len(texts), characters=sum(map(len, texts)), skips=dict(skips))
    return texts, chats, seen, info


def text_metrics(tok, texts):
    ids = tok.encode(texts, num_threads=1)
    reserved = set(SPECIAL_TOKEN_IDS_V1.values())
    for text, row in zip(texts, ids, strict=True):
        if (reserved.intersection(row) or tok.encode(text) != row or tok.decode(row) != text
                or "".join(tok.decode_stream(row)) != text
                or b"".join(tok.decode_single_token_bytes(i) for i in row) != text.encode("utf-8")):
            raise ValueError("Ordinary token, batch, stream or byte round-trip mismatch")
    size = sum(len(text.encode("utf-8")) for text in texts)
    tokens = sum(map(len, ids))
    chars = sum(map(len, texts))
    return dict(documents=len(texts), round_trips=len(ids), utf8_bytes=size, codepoints=chars,
                tokens=tokens, tokens_per_doc=tokens / len(texts),
                tokens_per_codepoint=tokens / chars if chars else None,
                bytes_per_token=size / tokens if tokens else None,
                token_reduction_vs_bytes=1 - tokens / size if size else None)


def chat_metrics(tok, chats):
    total = supervised = turns = 0
    special = SPECIAL_TOKEN_IDS_V1
    for chat in chats:
        ids, mask = tok.render_conversation(chat)
        reference, expected = [special["<|bos|>"]], [0]
        for index, message in enumerate(chat["messages"]):
            role = "assistant" if index % 2 else "user"
            body = tok.encode(message["content"])
            if tok.decode(body) != message["content"] or set(special.values()).intersection(body):
                raise ValueError("Turn content did not round-trip as ordinary tokens")
            reference.extend([special[f"<|{role}_start|>"], *body, special[f"<|{role}_end|>"]])
            expected.extend([0] + [index % 2] * (len(body) + 1))
        if (ids, mask) != (reference, expected) or not any(mask):
            raise ValueError("Role boundary or assistant supervision mismatch")
        turns += len(chat["messages"])
        total += len(ids)
        supervised += sum(mask)
    return dict(dialogues=len(chats), messages=turns, tokens=total, supervised=supervised,
                mean=total / len(chats) if chats else None)


def verify(tok, texts, chats):
    if any(tok.encode_special(k) != v for k, v in SPECIAL_TOKEN_IDS_V1.items()):
        raise ValueError("Special token identity changed")
    probes = {label: text_metrics(tok, examples) for label, examples in PROBES.items()}
    multi = [c for c in chats if len(c["messages"]) >= 4]
    if not multi:
        raise ValueError("A multi-turn validation dialogue is required")
    return dict(validation=text_metrics(tok, texts), probes=probes, chat=chat_metrics(tok, chats),
                multi_turn=chat_metrics(tok, multi))


def measure(tok, texts, warmup):
    """Measure one call per document, including ordinary Python list/string creation."""
    for _ in range(warmup):
        for text in texts:
            tok.decode(tok.encode(text))
    start = time.perf_counter()
    encoded = [tok.encode(text) for text in texts]
    middle = time.perf_counter()
    decoded = [tok.decode(row) for row in encoded]
    end = time.perf_counter()
    if decoded != texts:
        raise ValueError("Timed decoding disagrees with the input")
    sizes = sum(map(len, encoded)), sum(len(text.encode("utf-8")) for text in texts)
    result = {}
    for op, seconds in (("encode", middle - start), ("decode", end - middle)):
        result[f"{op}_seconds"] = seconds
        result[f"{op}_tokens_s"] = sizes[0] / seconds
        result[f"{op}_mib_s"] = sizes[1] / seconds / 2**20
    return result


def summary(values):
    avg = statistics.mean(values)
    sd = statistics.stdev(values)
    return {"mean": avg, "sd": sd, "cv": sd / avg}


def benchmark(train, val, chats, sizes, runs, warmup, *, mode="bpe"):
    results = {}
    for rep in range(runs):
        for size in sizes[::1 if rep % 2 == 0 else -1]:
            start = time.perf_counter()
            fitted = RustBPETokenizer.train_from_iterator(iter(train), size, mode=mode)
            fit_seconds = time.perf_counter() - start
            if fitted.get_vocab_size() != size:
                raise ValueError(f"Expected {size} entries, fitted {fitted.get_vocab_size()}. {underfill_reason(mode)}")
            snapshot = fitted.to_snapshot_bytes()
            sha = hashlib.sha256(snapshot).hexdigest()
            tok = RustBPETokenizer.from_snapshot_bytes(snapshot, expected_vocab_size=size)
            if size not in results:
                if fitted.encode(val, num_threads=1) != tok.encode(val, num_threads=1):
                    raise ValueError("Snapshot changed the validation token IDs")
                results[size] = dict(snapshot_sha256=sha, snapshot_bytes=len(snapshot),
                                     target_vocab_size=size, actual_vocab_size=tok.get_vocab_size(),
                                     checks=verify(tok, val, chats), runs=[])
            if results[size]["snapshot_sha256"] != sha:
                raise ValueError("Repeated fits produced different snapshots")
            times = measure(tok, val, warmup)
            results[size]["runs"].append(dict(fit_seconds=fit_seconds, **times))
    for row in results.values():
        row["summary"] = {k: summary([r[k] for r in row["runs"]]) for k in row["runs"][0]}
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/dialogue/train/part-00000.parquet"))
    parser.add_argument("--val", type=Path, default=Path("data/dialogue/val/part-00000.parquet"))
    parser.add_argument("--train-count", type=int, default=30_000)
    parser.add_argument("--val-count", type=int, default=4_000)
    parser.add_argument("--sizes", nargs=2, type=int, default=(13_000, 32_768))
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--mode", choices=TOKENIZER_MODES, default="bpe")
    parser.add_argument("--output", type=Path, required=True, help="New JSON path, never overwritten")
    args = parser.parse_args(argv)
    if (args.runs < 2 or args.runs % 2 or args.sizes[0] == args.sizes[1]
            or min(args.train_count, args.val_count, args.warmup) < 1):
        parser.error("Provide distinct vocabularies, positive sample counts, warmups and even runs >= 2")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output must be a new file")
    if args.train.samefile(args.val) or digest(args.train) == digest(args.val):
        parser.error("Train and validation must be distinct files with distinct content")
    train, _, keys, train_info = sample(args.train, args.train_count)
    val, chats, _, val_info = sample(args.val, args.val_count, keys)
    results = benchmark(train, val, chats, args.sizes, args.runs, args.warmup, mode=args.mode)
    env = dict(python=platform.python_version(), platform=platform.platform(),
               threads={k: os.getenv(k) for k in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
               versions={p: version(p) for p in ("pyarrow", "rustbpe", "tiktoken", "torch")})
    behavior = tokenizer_behavior(args.mode)
    report = dict(environment=env, train=train_info, validation=val_info, warmup=args.warmup,
                  order=list(args.sizes), order_policy="alternating", tokenizer_behavior=behavior,
                  pattern=native_split_pattern(behavior["pretokenizer"]),
                  script_sha256=digest(Path(__file__)), results=results)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
