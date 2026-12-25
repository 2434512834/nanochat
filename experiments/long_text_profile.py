"""Measure unmodified CPU tokenization on held-out LongBench contexts only."""
import argparse
import hashlib
import json
import time
import tracemalloc
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanochat.tokenizer import RustBPETokenizer


def profile(tok, text):
    bos = tok.get_bos_token_id()
    end = tok.encode_special("<|assistant_end|>")
    ref = tok.encode(text, prepend=bos, append=end)
    if ref[0] != bos or ref[-1] != end or tok.decode(ref[1:-1]) != text:
        raise ValueError("boundary or text mismatch")

    def encode():
        return tok.encode(text, prepend=bos, append=end)

    tracemalloc.start()
    encode()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    wait = 0.
    with ThreadPoolExecutor(1) as pool:
        for i in range(200):
            if i == 100:
                start, cpu = time.perf_counter(), time.process_time()
            job = pool.submit(encode)
            before = time.perf_counter()
            ids = job.result()
            if i >= 100:
                wait += time.perf_counter()-before
            if ids != ref:
                raise ValueError("tokenization drift")
    wall = time.perf_counter()-start
    return dict(arm="whole", chars=len(text), tokens=len(ref), python_peak_bytes=peak, step_ms=10*wall,
                cpu_ms=(time.process_time()-cpu)*10, data_ms=wait*10, input_s=100*len(ref)/wall,
                text_sha256=hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        with archive.open("data/multifieldqa_zh.jsonl") as f:
            text = max((json.loads(line)["context"] for line in f), key=len)
    sha = hashlib.sha256((args.tokenizer / "tokenizer.json").read_bytes()).hexdigest()
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer, expected_sha256=sha)
    print(json.dumps(profile(tokenizer, text)))
