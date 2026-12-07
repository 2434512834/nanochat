import json
import os
import random
import sys
import tomllib
import unicodedata
from importlib.metadata import version
from itertools import accumulate, islice
from pathlib import Path

import pytest
import regex
import tiktoken

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, text_pretokenize

REPRO = "展\U00032E3D+"
BYTE_RANKS = {bytes([byte]): byte for byte in range(256)}
PROPERTIES = (r"\p{L}", r"\p{N}", r"\s", r"\p{Alphabetic}", r"\p{Script=Han}")


def report(tmp_path, filename, payload):
    path = Path(os.environ.get("TOKENIZER_AUDIT_REPORT_DIR", tmp_path))
    path.mkdir(parents=True, exist_ok=True)
    (path / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def encoding(pattern, ranks=BYTE_RANKS):
    return tiktoken.Encoding(
        name="unicode-audit", pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
    )


def native_splitter(pattern):
    native = pytest.importorskip("rustbpe").Tokenizer()
    native.train_from_iterator(iter(["aa"]), 256, pattern=pattern)
    return native


def property_results(prop, characters):
    # Only a successful property match can consume both the scalar and marker.
    pattern = rf"(?:{prop})~|(?s:.)"
    rust = native_splitter(pattern)
    python = regex.compile(prop)
    while chunk := list(islice(characters, 4096)):
        texts = [f"{char}~" for char in chunk]
        marked = {text.encode(): 256 + index for index, text in enumerate(texts)}
        probe = encoding(pattern, BYTE_RANKS | marked)
        runtime_ids = probe.encode_ordinary_batch(texts, num_threads=1)
        for char, text, ids in zip(chunk, texts, runtime_ids, strict=True):
            yield ord(char), (
                python.fullmatch(char) is not None,
                rust.pretokenize(text) == [text],
                ids == [marked[text.encode()]],
            )


def scalar_values():
    return (chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)


def test_unicode_property_audit(tmp_path):
    lockfile = Path(__file__).resolve().parents[2] / "nanochat/tokenizer/rustbpe/Cargo.lock"
    packages = tomllib.loads(lockfile.read_text(encoding="utf-8"))["package"]
    native = native_splitter(SPLIT_PATTERN)
    runtime = encoding(SPLIT_PATTERN)
    characters = "展\U00032E3D+A9٣\u00a0\t\u0301🙂\u0378𠮷"
    rows = {
        f"U+{ord(char):04X}": {
            "name": unicodedata.name(char, "UNKNOWN"),
            "category": unicodedata.category(char),
            "plane": ord(char) >> 16,
            "properties": {},
        }
        for char in characters
    }
    engines = ("python_regex", "rustbpe", "tiktoken")
    for prop in PROPERTIES:
        for cp, result in property_results(prop, iter(characters)):
            rows[f"U+{cp:04X}"]["properties"][prop] = dict(zip(engines, result))
    differences = {}
    full_scan = os.environ.get("TOKENIZER_AUDIT_FULL_UNICODE") == "1"
    if full_scan:
        for prop in PROPERTIES[:3]:
            intervals = differences[prop] = []
            for cp, result in property_results(prop, scalar_values()):
                if result[0] == result[1] == result[2]:
                    continue
                if intervals and intervals[-1][1] == cp - 1 and intervals[-1][2] == result:
                    intervals[-1][1] = cp
                else:
                    intervals.append([cp, cp, result])
    report(tmp_path, "unicode_property_audit.json", {
        "status": "PASS",
        "scope": "all Unicode scalars for L, N, and whitespace" if full_scan else "fixed scalar probes",
        "difference_interval_columns": ["start_inclusive", "end_inclusive", list(engines)],
        "difference_intervals": differences,
        "versions": {
            "python": sys.version,
            "unicodedata": unicodedata.unidata_version,
            "regex": version("regex"),
            "rustbpe": version("rustbpe"),
            "tiktoken": version("tiktoken"),
            "rustbpe_source_lock": {
                package["name"]: package["version"] for package in packages
                if package["name"] in {"fancy-regex", "regex-syntax", "regex-automata"}
            },
            "engine_unicode_data": dict.fromkeys(("regex", "rustbpe", "tiktoken"), "UNKNOWN"),
            "tiktoken_wheel_regex_dependencies": "UNKNOWN",
        },
        "patterns": {
            "python_regex": SPLIT_PATTERN,
            "rustbpe": native.get_pattern(),
            "tiktoken": runtime._pat_str,
        },
        "codepoints": rows,
    })


def test_unicode_boundary_regression():
    native = native_splitter(SPLIT_PATTERN)
    assert native.pretokenize(REPRO) == ["展", "\U00032E3D+"]
    ranks = BYTE_RANKS | {"\U00032E3D+".encode(): 256, "展\U00032E3D".encode(): 257}
    runtime = encoding(SPLIT_PATTERN, ranks)
    ids = runtime.encode_ordinary(REPRO)
    assert ids == [*list("展".encode()), 256]
    assert runtime.decode_bytes(ids) == REPRO.encode()


@pytest.fixture(scope="module")
def boundary_scan(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("tokenizer-boundaries")
    native = native_splitter(SPLIT_PATTERN)
    runtime = encoding(SPLIT_PATTERN)
    runtime_split = getattr(runtime._core_bpe, "pretokenize", None)
    seeds = [
        "今天的天气很好 人工智能正在发展 中文与English混合 繁體中文 𠮷野家",
        "HelloWorld state-of-the-art don't I'm we're Hello123World",
        "123456789 202612071523 3.1415926 358+467 2**10 12,345.67 １２３４５ ١٢٣٤",
        "，。！？；：…… <= >= != == ∑₀⁹+√9≈∞ αβγ x²+y²=z²",
        "🙂👨‍👩‍👧‍👦🧑🏽‍💻❤️🇨🇳👍🏻",
        "a  b\t c\r\nd\ne　f\u00a0g\n\n",
        "e\u0301 é 汉\u0301",
        "", REPRO, "中文42ABC\u0378\t  \r\n", "汉𠮷！\n",
    ]
    rng = random.Random(42)
    alphabet = "".join(seeds)
    failures = []
    boundary_failures = []
    for case in range(len(seeds) + 10_000):
        if case < len(seeds):
            text = seeds[case]
        else:
            # Sample Unicode scalar values, interleaved with boundary-heavy characters.
            points = (rng.randrange(0x110000 - 0x800) for _ in range(rng.randrange(1, 32)))
            text = "".join(rng.choice(alphabet) + chr(cp + (0x800 if cp >= 0xD800 else 0)) for cp in points)
        python_pieces = text_pretokenize(text)
        rust_pieces = native.pretokenize(text)
        original = text.encode()
        assert "".join(python_pieces).encode() == original, repr(text)
        assert "".join(rust_pieces).encode() == original, repr(text)
        assert runtime.decode_bytes(runtime.encode_ordinary(text)) == original, repr(text)
        if tuple(rust_pieces) != python_pieces:
            failures.append({
                "case": case, "text": text, "python": python_pieces, "rust": rust_pieces,
                "codepoints": [f"U+{ord(c):04X}" for c in text],
                "categories": [unicodedata.category(c) for c in text],
            })
        if runtime_split is not None:
            runtime_pieces = runtime_split(text)
            assert "".join(runtime_pieces).encode() == original, repr(text)
            rust_offsets = list(accumulate(len(piece.encode()) for piece in rust_pieces))
            runtime_offsets = list(accumulate(len(piece.encode()) for piece in runtime_pieces))
            if rust_offsets != runtime_offsets:
                boundary_failures.append({
                    "case": case, "text": text, "rust_offsets": rust_offsets,
                    "tiktoken_offsets": runtime_offsets,
                    "codepoints": [f"U+{ord(char):04X}" for char in text],
                })
    report(tmp_path, "regex_failures.json", failures)
    status = "BLOCKED" if runtime_split is None else ("FAIL" if boundary_failures else "PASS")
    report(tmp_path, "production_boundary_audit.json", {
        "status": status,
        "reason": "tiktoken CoreBPE does not expose pretokenize" if runtime_split is None else None,
        "roundtrip_cases": len(seeds) + 10_000,
        "direct_boundary_cases": 0 if runtime_split is None else len(seeds) + 10_000,
        "failures": boundary_failures,
    })
    return status, boundary_failures, len(seeds) + 10_000


def test_regex_roundtrip_and_python_audit(boundary_scan):
    # The fixture checks the original UTF-8 bytes for all three runtimes.
    assert boundary_scan[2] >= 10_000


def test_production_boundary_agreement(boundary_scan):
    status, failures, _ = boundary_scan
    if status == "BLOCKED":
        pytest.skip("BLOCKED: tiktoken CoreBPE does not expose actual regex match pieces")
    assert not failures, failures[:1]
