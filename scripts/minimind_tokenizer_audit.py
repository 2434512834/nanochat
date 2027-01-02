"""Track native tokenizer fidelity and token budgets against MiniMind's 6400-entry tokenizer."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from nanochat.dataset import parquets_iter_batched
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, tokenizer_sha256
from nanochat.tokenizer_dictionary import dictionary_coverage, load_dictionary
from data.parquet.quality import sha256_file
from scripts.minimind_eval import BASELINE, BASELINE_FILES, BASELINE_REVISION


PROBES = {
    "chinese": ["请解释为什么天空呈现蓝色。", "南京市长江大桥的长度是多少？", "汉字、標點、扩展字𠀀与全角１２３。"],
    "english": ["Explain why the sky is blue.", "Several spaces  and \t tabs\nwith a trailing newline.\n"],
    "numbers": ["计算 98231 × 41；范围 -0.25 到 +1.2e-4；编号 00042。", "2026-12-31 14:20:00"],
    "code": ['def first_unique(items):\n    """Return the first distinct item."""\n    return next(iter(dict.fromkeys(items)), None)\n',
             'SELECT id, title FROM notes WHERE id >= 42 ORDER BY id LIMIT 10;\n'],
    "unicode": ["你好，world 👩🏽‍💻 Café e\u0301\r\n", "八个空格：        缩进\t\t尾部 "],
    "tool_json": ['{"tool":"weather","city":"杭州","days":3}', '{"tool":"finish","answer":"查询完毕。"}'],
}


def measure(native, official, rows):
    report = defaultdict(lambda: dict(rows=0, characters=0, nanochat_tokens=0, minimind_tokens=0,
                                     nanochat_roundtrip_errors=0, minimind_roundtrip_errors=0))
    for group, text in rows:
        ours = native.encode(text)
        theirs = official.encode(text, add_special_tokens=False).ids
        row = report[group]
        row["rows"] += 1
        row["characters"] += len(text)
        row["nanochat_tokens"] += len(ours)
        row["minimind_tokens"] += len(theirs)
        row["nanochat_roundtrip_errors"] += native.decode(ours) != text
        row["minimind_roundtrip_errors"] += official.decode(theirs, skip_special_tokens=False) != text
    for row in report.values():
        row["token_ratio"] = row["nanochat_tokens"] / max(1, row["minimind_tokens"])
    return report


def main():
    from itertools import islice
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--baseline-tokenizer-dir", type=Path, action="append", default=[],
                        help="Additional native 6400-entry tokenizer to compare on the same rows (repeatable)")
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--official-tokenizer", type=Path, required=True,
                        help="tokenizer.json from the pinned MiniMind release")
    parser.add_argument("--validation-rows", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.validation_rows < 1:
        parser.error("--validation-rows must be positive")
    ours = RustBPETokenizer.from_directory(args.tokenizer_dir)
    if sha256_file(args.official_tokenizer) != BASELINE_FILES["tokenizer.json"]:
        raise ValueError("MiniMind tokenizer bytes differ from the pinned release")
    official = Tokenizer.from_file(str(args.official_tokenizer))
    specials = {token: ours.encode_special(token) for token in SPECIAL_TOKENS}
    if (ours.get_vocab_size() != 6400 or official.get_vocab_size() != 6400
            or len(set(specials.values())) != len(specials)
            or ours.get_bos_token_id() != specials["<|bos|>"]
            or any(not 0 <= token < 6400 for token in specials.values())):
        raise ValueError("Tokenizer vocabulary or special-token IDs differ from the comparison contract")
    validation = (("heldout_base", text) for batch in parquets_iter_batched("val", data_dir=args.validation_data)
                  for text in batch)
    rows = ((group, text) for group, samples in PROBES.items() for text in samples)
    samples = (*rows, *islice(validation, args.validation_rows))
    result = measure(ours, official, samples)
    categories, dictionary_files = load_dictionary(include_two_character_words=True)
    coverage = {
        "candidate": dictionary_coverage(categories, ours.encode, ours.decode),
        "minimind": dictionary_coverage(
            categories, lambda text: official.encode(text, add_special_tokens=False).ids,
            lambda ids: official.decode(ids, skip_special_tokens=False),
        ),
    }
    baselines = []
    for directory in args.baseline_tokenizer_dir:
        baseline = RustBPETokenizer.from_directory(directory)
        if baseline.get_vocab_size() != 6400:
            raise ValueError(f"Expected a 6400-entry baseline tokenizer: {directory}")
        digest = tokenizer_sha256(baseline)
        baselines.append(dict(directory=str(directory), sha256=digest, results=measure(baseline, official, samples)))
        coverage[digest] = dictionary_coverage(categories, baseline.encode, baseline.decode)
    checks = dict(vocab_size=6400, nanochat_sha256=tokenizer_sha256(ours), official_model=BASELINE,
                  official_revision=BASELINE_REVISION, special_tokens=specials, results=result,
                  baselines=baselines, dictionary_files=dictionary_files, dictionary_coverage=coverage)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(checks, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "results": result}, ensure_ascii=False))
    comparisons = [result, *(baseline["results"] for baseline in baselines)]
    if (not result["heldout_base"]["rows"]
            or any(row[key] for comparison in comparisons for row in comparison.values()
                   for key in ("nanochat_roundtrip_errors", "minimind_roundtrip_errors"))
            or any(row["roundtrip_errors"] for report in coverage.values() for row in report.values())):
        raise ValueError("Tokenizer fidelity audit failed")


if __name__ == "__main__":
    main()
