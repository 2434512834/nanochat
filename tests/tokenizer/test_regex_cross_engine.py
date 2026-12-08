import hashlib
import json
import os
import random
import sys
import unicodedata
from importlib.metadata import version
from itertools import accumulate, islice
from pathlib import Path

import pytest
import regex
import tiktoken

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from nanochat.tokenizer.tokenizer import (
    SPLIT_PATTERN,
    TOKENIZER_ADDED_TOKENS,
    _PYTHON_LETTER,
    _PYTHON_NUMBER,
    text_pretokenize,
)

REPRO = "展\U00032E3D+"
BYTE_RANKS = {bytes([byte]): byte for byte in range(256)}
PROPERTIES = (r"\p{L}", r"\p{N}", r"\s", r"\p{Alphabetic}", r"\p{Script=Han}")


def report(tmp_path, filename, payload):
    path = Path(os.environ.get("TOKENIZER_AUDIT_REPORT_DIR", tmp_path))
    path.mkdir(parents=True, exist_ok=True)
    (path / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def encoding(pattern, ranks=BYTE_RANKS, special_tokens=None):
    return tiktoken.Encoding(
        name="unicode-audit", pat_str=pattern, mergeable_ranks=ranks, special_tokens=special_tokens or {}
    )


def native_splitter(pattern):
    from rustbpe import Tokenizer

    native = Tokenizer()
    # Configure the compiled pattern using the base byte vocabulary with zero merges.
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
    compatible_properties = {
        PROPERTIES[0]: regex.compile(_PYTHON_LETTER, regex.V1),
        PROPERTIES[1]: regex.compile(_PYTHON_NUMBER, regex.V1),
        PROPERTIES[2]: regex.compile(PROPERTIES[2]),
    }
    for prop in PROPERTIES:
        for cp, result in property_results(prop, iter(characters)):
            rows[f"U+{cp:04X}"]["properties"][prop] = dict(zip(engines, result))
            compatible = compatible_properties.get(prop)
            if compatible is not None:
                rows[f"U+{cp:04X}"]["properties"][prop]["python_compatible"] = (
                    compatible.fullmatch(chr(cp)) is not None
                )
    differences = {}
    remaining = dict.fromkeys(PROPERTIES[:3], 0)
    full_scan = os.environ.get("TOKENIZER_AUDIT_FULL_UNICODE") == "1"
    if full_scan:
        for prop in PROPERTIES:
            intervals = differences[prop] = []
            compatible = compatible_properties.get(prop)
            for cp, result in property_results(prop, scalar_values()):
                if compatible is not None:
                    fixed = compatible.fullmatch(chr(cp)) is not None
                    remaining[prop] += int(not (fixed == result[1] == result[2]))
                if result[0] == result[1] == result[2]:
                    continue
                if intervals and intervals[-1][1] == cp - 1 and intervals[-1][2] == result:
                    intervals[-1][1] = cp
                else:
                    intervals.append([cp, cp, result])
    filename = "unicode_property_diff.json" if full_scan else "unicode_property_probes.json"
    report(tmp_path, filename, {
        "status": "FAIL" if any(remaining.values()) else "PASS",
        "remaining_production_property_differences": remaining,
        "scope": "all Unicode scalars for all five properties" if full_scan else "fixed scalar probes",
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
            "engine_unicode_data": {
                "regex_release_documentation": "17.0.0",
                "rustbpe_locked_regex_syntax_table": "16.0.0",
                "tiktoken_installed_wheel": "UNKNOWN",
            },
            "tiktoken_wheel_regex_dependencies": "UNKNOWN",
        },
        "patterns": {
            "python_regex": SPLIT_PATTERN,
            "rustbpe": native.get_pattern(),
            "tiktoken": runtime._pat_str,
        },
        "codepoints": rows,
    })
    assert not any(remaining.values())


def test_unicode_boundary_regression():
    native = native_splitter(SPLIT_PATTERN)
    assert native.pretokenize(REPRO) == ["展", "\U00032E3D+"]
    assert text_pretokenize(REPRO) == tuple(native.pretokenize(REPRO))
    ranks = BYTE_RANKS | {"\U00032E3D+".encode(): 256, "展\U00032E3D".encode(): 257}
    runtime = encoding(SPLIT_PATTERN, ranks)
    ids = runtime.encode_ordinary(REPRO)
    assert ids == [*list("展".encode()), 256]
    assert runtime.decode_bytes(ids) == REPRO.encode()


def prove_boundary_sequence(text, expected, special_ids=None, allowed=()):
    """Read pieces from core output with an exact boundary certificate."""
    pieces = [part.encode() for part in expected]
    specials = {token.encode(): rank for token, rank in (special_ids or {}).items()}
    candidates = dict(BYTE_RANKS)
    next_rank = max([255, *specials.values()]) + 1
    # If two emitted tokens belonged to one regex match, their concatenation
    # would still be a legal merge. The native BPE cannot stop in that state.
    for token in (*pieces, *(left + right for left, right in zip(pieces, pieces[1:]))):
        if token not in candidates:
            candidates[token] = next_rank
            next_rank += 1
    probe = encoding(SPLIT_PATTERN, candidates, special_ids)
    if special_ids:
        ids = probe.encode(text, allowed_special=set(allowed), disallowed_special=())
    else:
        ids = probe.encode_ordinary(text)
    allowed_bytes = {token.encode() for token in allowed}
    wanted = [specials[token] if token in allowed_bytes else candidates[token] for token in pieces]
    observed = probe.decode_tokens_bytes(ids)
    assert ids == wanted and observed == pieces, (repr(text), observed, pieces)
    assert b"".join(observed) == text.encode()
    return observed


def audit_cases():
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
    yield from seeds
    for _ in range(10_000):
        points = (rng.randrange(0x110000 - 0x800) for _ in range(rng.randrange(1, 32)))
        yield "".join(rng.choice(alphabet) + chr(cp + (0x800 if cp >= 0xD800 else 0)) for cp in points)
    yield from (
        "汉\U000E0100字 a\u0301️ 🧑🏽‍💻",
        "日常对话\n  Hello42  ٣。\r\n",
        "上下文 mixed 123 ！🙂\n" * 4096,
        *TOKENIZER_ADDED_TOKENS,
    )


def test_production_boundary_agreement(tmp_path):
    native = native_splitter(SPLIT_PATTERN)
    byte_runtime = encoding(SPLIT_PATTERN)
    original = regex.compile(SPLIT_PATTERN)
    original_properties = regex.compile("(?V1)(?-f)" + SPLIT_PATTERN)
    historical, failures = [], []
    cases = list(audit_cases())
    checked = 0
    for case, text in enumerate(cases):
        rust = native.pretokenize(text)
        python = list(text_pretokenize(text))
        legacy = original.findall(text)
        runtime_verified = True
        try:
            observed = prove_boundary_sequence(text, rust)
        except AssertionError as error:
            runtime_verified = False
            failures.append({"case": case, "engine": "tiktoken", "detail": str(error)})
        if python != rust:
            failures.append({"case": case, "engine": "python", "python": python, "rust": rust})
        if runtime_verified:
            checked += 1
            assert list(accumulate(map(len, observed))) == list(
                accumulate(len(piece.encode()) for piece in rust)
            )
            piece_ids = [token for piece in observed for token in byte_runtime._encode_single_piece(piece)]
            assert piece_ids == byte_runtime.encode_ordinary(text) == list(text.encode())
        if case < 10_011 and legacy != rust:
            property_only = original_properties.findall(text) == legacy and python == rust
            historical.append({
                "case": case, "text": text, "before_python": legacy, "rust": rust,
                "after_python": python, "tiktoken_verified": runtime_verified,
                "classification": "C" if property_only and runtime_verified else "F",
            })
    counts = dict.fromkeys("ABCDEF", 0)
    for entry in historical:
        counts[entry["classification"]] += 1
    baseline_sha256 = hashlib.sha256(json.dumps([
        [row["case"], row["text"]] for row in historical
    ]).encode()).hexdigest()
    report(tmp_path, "boundary_regression.json", {
        "historical_cases": len(historical), "baseline_sha256": baseline_sha256,
        "classifications": counts, "cases": historical,
    })
    report(tmp_path, "pretokenization_ab.json", {
        "status": "PASS" if not failures else "FAIL",
        "cases": len(cases), "verified": checked, "failures": failures,
        "historical_regressions": len(historical), "unexplained": counts["F"],
    })
    assert len(historical) == 973
    assert baseline_sha256 == "bc632ea9c39cc858e5d4773e3b7bcc5eec7259d1b75532efdd120aeb2814ad63"
    assert counts["F"] == 0
    assert not failures, failures[:5]


def test_certifier_rejects_missing_or_invented_boundary():
    assert prove_boundary_sequence("1中文", ["1", "中文"]) == [b"1", "中文".encode()]
    with pytest.raises(AssertionError):
        prove_boundary_sequence("1中文", ["1中文"])
    with pytest.raises(AssertionError):
        prove_boundary_sequence("1中文", ["1", "中", "文"])


@pytest.mark.parametrize(("text", "pieces"), [
    ("I'm WE'RE", ["I", "'m", " WE", "'RE"]),
    ("  hello", [" ", " hello"]),
    ("ا٣９!", ["ا", "٣", "９", "!"]),
    ("符 <=\r\n", ["符", " <=\r\n"]),
    ("汉\t \n", ["汉", "\t \n"]),
    ("e\u0301汉", ["e", "\u0301汉"]),
    ("汉\U000E0100字", ["汉", "\U000E0100字"]),
    ("🙂👨‍👩‍👧", ["🙂👨‍👩‍👧"]),
    ("\t ", ["\t "]),
])
def test_pretokenization_rule_priority(text, pieces):
    assert list(text_pretokenize(text)) == native_splitter(SPLIT_PATTERN).pretokenize(text) == pieces
    assert prove_boundary_sequence(text, pieces) == [piece.encode() for piece in pieces]


def test_special_token_boundaries():
    special_ids = {token: 12989 + i for i, token in enumerate(TOKENIZER_ADDED_TOKENS)}
    native = native_splitter(SPLIT_PATTERN)
    for token in special_ids:
        prefix, suffix = "汉 \n ", "\u0301中文42"
        text = prefix + token + token + suffix
        expected = [*native.pretokenize(prefix), token, token, *native.pretokenize(suffix)]
        assert expected == [*text_pretokenize(prefix), token, token, *text_pretokenize(suffix)]
        prove_boundary_sequence(text, expected, special_ids, [token])
        prove_boundary_sequence(text, native.pretokenize(text), special_ids)
