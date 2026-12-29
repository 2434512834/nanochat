"""Lossless tokenizer compression, boundary and throughput metrics."""

import hashlib
import json
import time
from pathlib import Path

import regex

HAN = regex.compile(r"\p{Han}\Z")
GOLD_DEFAULT = Path(__file__).resolve().parents[1] / "data" / "tokenizer_zh_regression.json"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def gold(path):
    payload = Path(path).read_bytes()
    data = json.loads(payload)
    if not isinstance(data, dict) or not isinstance(data.get("annotation_standard"), str) or not data["annotation_standard"]:
        raise ValueError("Gold file needs an annotation standard")
    samples = data.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Gold file needs samples")
    for row in samples:
        if (not isinstance(row, dict) or not isinstance(row.get("text"), str)
                or not isinstance(row.get("words"), list)
                or not all(isinstance(word, str) and word for word in row["words"])
                or "".join(row["words"]) != row["text"]):
            raise ValueError("Gold words must concatenate to the original text")
    texts = [row["text"] for row in samples]
    if len(texts) != len(set(texts)):
        raise ValueError("Gold texts must be unique")
    return data, hashlib.sha256(payload).hexdigest()


def boundaries(tok, samples):
    correct = predicted = reference = merged = split_inside = han_chars = whole = whole_hit = total_tokens = total_bytes = 0
    roundtrips = 0
    tokens_touching_han = total_characters = 0
    unique_han = set()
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
            unique_han.add(char)
            split_inside += any(offsets[i] < end < offsets[i + 1] for end in ends)
        tokens_touching_han += sum(any(HAN.fullmatch(text[i]) and start < offsets[i + 1] and end > offsets[i]
                                       for i in range(len(text))) for start, end in token_ranges)
        total_tokens += len(ids)
        total_bytes += len(raw)
        total_characters += len(text)
    precision = correct / predicted if predicted else None
    recall = correct / reference if reference else None
    f1 = ratio(2 * correct, predicted + reference)
    covered = sum(len(ids) == 1 for ids in tok.encode(sorted(unique_han), num_threads=1))
    return {
        "boundary_precision": precision, "boundary_recall": recall, "boundary_f1": f1,
        "cross_word_merge_rate": merged / reference if reference else None,
        "han_internal_split_rate": split_inside / han_chars if han_chars else None,
        "whole_han_word_single_token_rate": whole_hit / whole if whole else None,
        "tokens_per_han_character": tokens_touching_han / han_chars if han_chars else None,
        "utf8_bytes_per_token": total_bytes / total_tokens if total_tokens else None,
        "tokens_per_character": ratio(total_tokens, total_characters),
        "han_single_token_coverage": ratio(covered, len(unique_han)),
        "roundtrip_success_rate": ratio(roundtrips, len(samples)),
        "counts": {"gold_boundaries": reference, "predicted_boundaries": predicted,
                   "correct_boundaries": correct, "han_characters": han_chars,
                   "han_words": whole, "tokens": total_tokens, "utf8_bytes": total_bytes,
                   "characters": total_characters, "distinct_han": len(unique_han)},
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
    size = sum(len(text.encode("utf-8")) for text in texts)
    return {"encode_tokens_per_second": ratio(count, middle - start),
            "decode_tokens_per_second": ratio(count, end - middle),
            "encode_utf8_bytes_per_second": ratio(size, middle - start),
            "decode_utf8_bytes_per_second": ratio(size, end - middle)}




def underfill_reason(mode):
    if mode == "character":
        return "The sampled Train stream contains fewer distinct non-ASCII Unicode characters than the available slots."
    return "The sampled Train stream and split rules supply fewer eligible BPE merges than the available slots."


def document_metrics(tok, batches):
    """Measure independently encoded documents across every supplied batch."""
    documents = nonempty = characters = han = utf8_bytes = tokens = roundtrips = 0
    encode_seconds = decode_seconds = 0.0
    for batch in batches:
        batch = list(batch)
        start = time.perf_counter()
        encoded = tok.encode(batch, num_threads=1)
        middle = time.perf_counter()
        restored = [tok.decode(ids) for ids in encoded]
        finish = time.perf_counter()
        encode_seconds += middle - start
        decode_seconds += finish - middle
        for text, ids, restored_text in zip(batch, encoded, restored, strict=True):
            documents += 1
            nonempty += bool(text)
            characters += len(text)
            han += sum(HAN.fullmatch(char) is not None for char in text)
            utf8_bytes += len(text.encode("utf-8"))
            tokens += len(ids)
            roundtrips += text == restored_text
    return {
        "documents": documents, "nonempty_documents": nonempty, "characters": characters, "han_characters": han,
        "utf8_bytes": utf8_bytes, "tokens": tokens,
        "utf8_bytes_per_token": ratio(utf8_bytes, tokens), "tokens_per_character": ratio(tokens, characters),
        "roundtrip_success_rate": ratio(roundtrips, documents),
        "encode_seconds": encode_seconds, "decode_seconds": decode_seconds,
        "encode_tokens_per_second": ratio(tokens, encode_seconds), "decode_tokens_per_second": ratio(tokens, decode_seconds),
        "encode_utf8_bytes_per_second": ratio(utf8_bytes, encode_seconds),
        "decode_utf8_bytes_per_second": ratio(utf8_bytes, decode_seconds),
    }
