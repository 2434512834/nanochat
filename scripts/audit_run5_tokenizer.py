"""Check the Run 5 Wikipedia tokenizer on independent text and Unicode probes."""

import argparse
from itertools import islice
import json
from pathlib import Path
import statistics
from time import perf_counter

import pyarrow.parquet as pq

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKEN_IDS, tokenizer_sha256


PROBES = {
    "chinese": ["今天天气不错，我们去江边散步吧。", "请帮我把下面这段话改得简短一些。", "青山遮不住，毕竟东流去。"],
    "mixed": ["请在 CPU 上跑 Python 3.12，路径是 /tmp/模型_v2。", "Don't stop！测试 API、C++ 和 GPT-4。", "上海Shanghai站开往 Beijing 的 G12"],
    "digits": ["00002468013579", "１２３４５６７８９０", "٣١٤١٥٩٢٦٥٣", "2026-12-24 08:01:05，价格 ¥1,234.50，误差±0.01%"],
    "punctuation": ["“真的吗？！”《春天》……——【注】", "¡Hola!?!:;\"'[](){}<>\\|/@#%", "中文，。！？、；：「」…—~"],
    "unicode": ["𠮷野家，龘，㐀，禰󠄀", "e\u0301|é|हिन्दी|العربية", "👩🏽‍💻👨‍👩‍👧‍👦🇨🇳🏳️‍🌈", "\x00\t\r\n \u3000\u200b\ufeff", "\ufffd"],
    "literal_controls": [f"中A7{symbol}。B" for symbol in SPECIAL_TOKEN_IDS],
    "empty": [""],
}


def text_metrics(tok, texts):
    ids = tok.encode(texts, num_threads=1)
    reserved = set(SPECIAL_TOKEN_IDS.values())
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


def validation_texts(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name in manifest["splits"]["val"]["shards"]:
        with pq.ParquetFile(root / name) as shard:
            for batch in shard.iter_batches(batch_size=512, columns=["text"]):
                yield from batch.column(0).to_pylist()


def audit(dataset, directory):
    tokenizer = RustBPETokenizer.from_directory(directory)
    if tokenizer.get_vocab_size() != 16384:
        raise ValueError("Run 5 requires a vocabulary of 16384")
    actual_special = {name: tokenizer.encode_special(name) for name in sorted(tokenizer.get_special_tokens())}
    if actual_special != SPECIAL_TOKEN_IDS:
        raise ValueError("Unexpected special token mapping")
    texts = list(islice(validation_texts(dataset), 4000))
    if len(texts) != 4000:
        raise ValueError("Insufficient Wikipedia validation documents")
    metrics = text_metrics(tokenizer, texts)
    probes = {name: text_metrics(tokenizer, examples) for name, examples in PROBES.items()}
    start = perf_counter()
    encoded = tokenizer.encode(texts, num_threads=4)
    encode_seconds = perf_counter() - start
    start = perf_counter()
    decoded = [tokenizer.decode(row) for row in encoded]
    decode_seconds = perf_counter() - start
    if decoded != texts:
        raise ValueError("Parallel batch encoding did not round-trip")
    bos = tokenizer.get_bos_token_id()
    if any(tokenizer.encode(text, prepend=bos) != [bos, *ids]
           for text, ids in zip(texts[:64], encoded[:64], strict=True)):
        raise ValueError("Inconsistent BOS insertion")
    lengths = list(map(len, encoded))
    percentiles = statistics.quantiles(lengths, n=100)
    cjk = sum(0x4E00 <= ord(ch) <= 0x9FFF for text in texts for ch in text)
    single_bytes = {token for token in set().union(*map(set, encoded))
                    if len(tokenizer.decode_single_token_bytes(token)) == 1}
    non_ascii_bytes = {token for token in single_bytes if tokenizer.decode_single_token_bytes(token)[0] >= 128}
    return {
        "tokenizer_sha256": tokenizer_sha256(tokenizer), "vocab_size": tokenizer.get_vocab_size(),
        "special_ids": actual_special, "validation": metrics, "probes": probes,
        "cjk_unified_chars_per_token": cjk / metrics["tokens"],
        "single_byte_token_fraction": sum(token in single_bytes for row in encoded for token in row) / metrics["tokens"],
        "non_ascii_byte_token_fraction": sum(token in non_ascii_bytes for row in encoded
                                            for token in row) / metrics["tokens"],
        "tokens_per_doc_p50_p90_p99": [percentiles[i] for i in (49, 89, 98)],
        "encode_tokens_per_second": metrics["tokens"] / encode_seconds,
        "decode_tokens_per_second": metrics["tokens"] / decode_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.dataset, args.tokenizer), ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
