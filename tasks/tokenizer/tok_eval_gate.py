"""Independent tokenizer quality gate.

This script is intentionally separate from ``scripts.tokenizer.tok_train``.  Training
produces a tokenizer artifact; this gate decides whether that artifact is good
enough for the current evaluation policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import tiktoken

from nanochat.fingerprints import (
    canonical_json_sha256,
    canonical_report_fingerprint,
    stable_file_snapshot,
    strict_json_loads,
)
from nanochat.report_artifacts import (
    atomic_write_bytes,
    atomic_write_json,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.tokenizer.tokenizer import (
    SPLIT_PATTERN,
    TOKENIZER_ADDED_TOKENS,
    TOKENIZER_SPECIAL_TOKENS,
    RustBPETokenizer,
    load_tokenizer_from_dir,
    count_han_chars,
    math_context_report,
    resolve_tokenizer_dir,
)
from tasks.tokenizer.tok_eval import (
    FIXED_EVAL_TEXTS,
    EvalText,
    evaluate_text_with_ids,
    evaluation_data_fingerprint,
    iter_evaluation_documents,
    sample_evaluation_documents,
    summarize,
    token_fragment_diagnostics,
)

REPORT_SCHEMA = "nanochat.tokenizer_eval_gate.v6"
MANIFEST_SCHEMA = "chat.tokenizer_eval_manifest.v1"
MIN_ZH_HAN_RATIO = 0.20
DEFAULT_MAX_BASE_BYTE_TOKEN_RATE = 0.65
DEFAULT_MAX_UTF8_FRAGMENT_TOKEN_RATE = 0.20
DEFAULT_MAX_ZH_UTF8_FRAGMENT_TOKEN_RATE = 0.15
DEFAULT_COMPARISON_SAMPLE_SIZE = 1_000
DEFAULT_COMPARISON_SEED = 20260726
COMPARISON_CSV_COLUMNS = (
    "样本序号",
    "语句",
    "本地BPE",
    "QWEN3",
    "本地BPE_token数",
    "QWEN3_token数",
    "本地BPE_QWEN3分词边界一致",
    "完整分词",
    "原始字符数",
    "来源文件",
    "来源行号",
)


@dataclass(frozen=True)
class GateThresholds:
    min_zh_chars_per_token: float
    min_en_chars_per_token: float
    min_code_chars_per_token: float
    min_math_chars_per_token: float
    max_base_byte_token_rate: float
    max_utf8_fragment_token_rate: float
    max_zh_utf8_fragment_token_rate: float | None
    min_qwen3_relative_compression: float | None


@dataclass(frozen=True)
class ComparisonSample:
    text: str
    source_path: Path
    source_row_number: int


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-type", choices=("bpe", "word"))
    parser.add_argument(
        "--roundtrip-only", action="store_true",
        help="Report compression metrics but enforce only roundtrip and reserved-token isolation.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default="",
        help="tokenizer artifact directory; defaults to NANOCHAT_BASE_DIR/tokenizer",
    )
    parser.add_argument(
        "--qwen3-tokenizer-json",
        default="",
        help="optional official Qwen3 tokenizer.json used as a merge-rank compression reference",
    )
    parser.add_argument(
        "--comparison-csv",
        default="",
        help=(
            "optional UTF-8-BOM CSV containing complete local-BPE and Qwen3 "
            "token lists for sampled manifest documents"
        ),
    )
    parser.add_argument(
        "--comparison-sample-size",
        type=int,
        default=DEFAULT_COMPARISON_SAMPLE_SIZE,
        help="number of non-empty manifest documents written to --comparison-csv (default: 1000)",
    )
    parser.add_argument(
        "--comparison-seed",
        type=int,
        default=DEFAULT_COMPARISON_SEED,
        help="deterministic corpus-row sampling seed",
    )
    parser.add_argument(
        "--eval-manifest",
        default="",
        help=(
            "independent evaluation manifest required for the corpus quality gate. "
            "Each set may point to a .parquet text file or a .txt file."
        ),
    )
    parser.add_argument("--output", default="", help="optional machine-readable JSON report")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing report")
    parser.add_argument("--max-chars-per-set", type=int, default=1_000_000)
    parser.add_argument("--min-zh-han-chars-per-token", "--min-zh-chars-per-token",
                        dest="min_zh_chars_per_token", type=float, default=1.0)
    parser.add_argument("--min-zh-documents", type=int, default=100)
    parser.add_argument("--min-zh-han-chars", type=int, default=1000)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--expected-vocab-size", type=int)
    parser.add_argument("--require-math-context", action="store_true")
    parser.add_argument("--min-en-chars-per-token", type=float, default=1.0)
    parser.add_argument("--min-code-chars-per-token", type=float, default=1.0)
    parser.add_argument("--min-math-chars-per-token", type=float, default=1.0)
    parser.add_argument(
        "--max-base-byte-token-rate",
        type=float,
        default=DEFAULT_MAX_BASE_BYTE_TOKEN_RATE,
        help=(
            "maximum fraction of eval tokens that remain single UTF-8 byte base tokens; "
            "the default 0.65 is a project regression threshold calibrated to the frozen 32K baseline"
        ),
    )
    parser.add_argument(
        "--max-utf8-fragment-token-rate",
        type=float,
        default=DEFAULT_MAX_UTF8_FRAGMENT_TOKEN_RATE,
        help=(
            "maximum fraction of eval tokens whose individual byte piece is not valid UTF-8; "
            "unlike the base-byte rate, this directly detects split Chinese/emoji byte fragments "
            "(default: 0.20)"
        ),
    )
    parser.add_argument(
        "--max-zh-utf8-fragment-token-rate",
        type=float,
        default=DEFAULT_MAX_ZH_UTF8_FRAGMENT_TOKEN_RATE,
        help=(
            "stricter fragment-rate ceiling for the zh evaluation group; "
            "use this to prevent English/code tokens from hiding weak Chinese coverage "
            "(default: 0.15)"
        ),
    )
    parser.add_argument(
        "--min-qwen3-relative-compression",
        type=float,
        default=None,
        help=(
            "optional minimum candidate/Qwen3 chars-per-token ratio for every shared group; "
            "0.80 allows the candidate to be at most 25 percent more token-heavy"
        ),
    )
    args = parser.parse_args(argv)
    if args.max_chars_per_set <= 0:
        parser.error("--max-chars-per-set must be > 0")
    if not args.roundtrip_only and not args.eval_manifest:
        parser.error("--eval-manifest is required unless --roundtrip-only is specified")
    if min(args.min_zh_documents, args.min_zh_han_chars) <= 0:
        parser.error("Chinese corpus minimums must be positive")
    if args.expected_vocab_size is not None and args.expected_vocab_size <= 0:
        parser.error("--expected-vocab-size must be positive")
    if args.comparison_sample_size <= 0:
        parser.error("--comparison-sample-size must be > 0")
    if args.comparison_csv and not args.eval_manifest:
        parser.error("--comparison-csv requires --eval-manifest")
    if args.comparison_csv and not args.qwen3_tokenizer_json:
        parser.error("--comparison-csv requires --qwen3-tokenizer-json")
    for name in (
        "min_zh_chars_per_token",
        "min_en_chars_per_token",
        "min_code_chars_per_token",
        "min_math_chars_per_token",
    ):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be > 0")
    if args.min_qwen3_relative_compression is not None and (
        not math.isfinite(args.min_qwen3_relative_compression)
        or args.min_qwen3_relative_compression <= 0
    ):
        parser.error("--min-qwen3-relative-compression must be > 0")
    if args.min_qwen3_relative_compression is not None and not args.qwen3_tokenizer_json:
        parser.error("--min-qwen3-relative-compression requires --qwen3-tokenizer-json")
    if not 0.0 <= args.max_base_byte_token_rate <= 1.0:
        parser.error("--max-base-byte-token-rate must be in [0, 1]")
    if not 0.0 <= args.max_utf8_fragment_token_rate <= 1.0:
        parser.error("--max-utf8-fragment-token-rate must be in [0, 1]")
    if (
        args.max_zh_utf8_fragment_token_rate is not None
        and not 0.0 <= args.max_zh_utf8_fragment_token_rate <= 1.0
    ):
        parser.error("--max-zh-utf8-fragment-token-rate must be in [0, 1]")
    return args


def _load_manifest_payload(path: Path) -> dict:
    try:
        payload = strict_json_loads(path.read_bytes(), source=path)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{path}: unable to read manifest: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _load_manifest_eval_texts_and_paths(
    manifest_path: str,
    *,
    max_chars_per_set: int,
    seed: int = 42,
) -> tuple[list[EvalText], list[Path]]:
    if (
        isinstance(max_chars_per_set, bool)
        or not isinstance(max_chars_per_set, int)
        or max_chars_per_set <= 0
    ):
        raise ValueError("max_chars_per_set must be a positive integer")
    path = Path(manifest_path).expanduser().resolve()
    payload = _load_manifest_payload(path)
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path} schema must be {MANIFEST_SCHEMA!r}")
    sets = payload.get("sets")
    if not isinstance(sets, list) or not sets:
        raise ValueError(f"{path} must contain a non-empty sets list")

    eval_texts = []
    input_paths = [path]
    seen_names = set()
    seen_paths = set()
    seen_text_digests = set()
    base_dir = path.parent
    for index, item in enumerate(sets):
        if not isinstance(item, dict):
            raise ValueError(f"{path} sets[{index}] must be an object")
        name = item.get("name")
        group = item.get("group")
        source = item.get("path")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path} sets[{index}].name must be a non-empty string")
        if group not in tuple(item.group for item in FIXED_EVAL_TEXTS):
            raise ValueError(f"{path} sets[{index}].group must be an explicit supported evaluation group")
        if not isinstance(source, str) or not source:
            raise ValueError(f"{path} sets[{index}].path must be a non-empty string")
        if name in seen_names:
            raise ValueError(f"{path} contains duplicate evaluation set name {name!r}")
        seen_names.add(name)
        source_path = Path(source)
        if not source_path.is_absolute():
            source_path = base_dir / source_path
        source_path = source_path.resolve()
        if source_path in seen_paths:
            raise ValueError(f"{path} repeats evaluation source {source_path}")
        seen_paths.add(source_path)
        input_paths.append(source_path)
        documents = sample_evaluation_documents([source_path], seed=seed, max_chars=max_chars_per_set)
        if not documents:
            raise ValueError(f"{source_path} produced no evaluation text")
        texts = sorted(set(documents))
        digest = canonical_json_sha256(texts)
        if digest in seen_text_digests:
            raise ValueError(f"{source_path} duplicates another evaluation sample")
        seen_text_digests.add(digest)
        if group == "zh":
            text = "".join(texts)
            non_space_chars = sum(not char.isspace() for char in text)
            if count_han_chars(text) < max(1, MIN_ZH_HAN_RATIO * non_space_chars):
                raise ValueError(
                    f"{source_path}: zh evaluation requires at least {MIN_ZH_HAN_RATIO:.0%} "
                    "Han characters among non-whitespace characters"
                )
        eval_texts.extend(EvalText(name=f"{name}:{index}", group=group, text=text)
                          for index, text in enumerate(texts, 1))
    return eval_texts, input_paths


def load_manifest_eval_texts(manifest_path: str, *, max_chars_per_set: int) -> list[EvalText]:
    eval_texts, _input_paths = _load_manifest_eval_texts_and_paths(
        manifest_path,
        max_chars_per_set=max_chars_per_set,
    )
    return eval_texts


def _parquet_row_group_counts(path: Path) -> tuple[int, ...]:
    with pq.ParquetFile(path) as reader:
        return tuple(
            reader.metadata.row_group(index).num_rows for index in range(reader.num_row_groups)
        )


def sample_comparison_documents(
    source_paths: list[Path],
    *,
    sample_size: int,
    seed: int,
) -> list[ComparisonSample]:
    """Uniformly sample complete manifest rows without loading whole Parquet files."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
        raise ValueError("comparison sample_size must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("comparison seed must be an integer")
    if not source_paths:
        raise ValueError("comparison sampling requires at least one corpus source")

    sources = []
    total_rows = 0
    for raw_path in source_paths:
        path = Path(raw_path).expanduser().resolve()
        if path.suffix == ".parquet":
            row_group_counts = _parquet_row_group_counts(path)
            row_count = sum(row_group_counts)
            source = {
                "path": path,
                "kind": "parquet",
                "row_count": row_count,
                "row_group_counts": row_group_counts,
            }
        elif path.suffix in {".txt", ".text"}:
            row_count = sum(1 for _ in iter_evaluation_documents(path))
            source = {
                "path": path,
                "kind": "text",
                "row_count": row_count,
            }
        else:
            raise ValueError(f"{path} must be .parquet, .txt, or .text")
        if row_count:
            source["global_start"] = total_rows
            total_rows += row_count
            source["global_end"] = total_rows
            sources.append(source)

    if total_rows < sample_size:
        raise ValueError(
            "comparison corpus contains fewer rows than requested: "
            f"rows={total_rows}, requested={sample_size}"
        )

    # Extra candidates replace rare empty/non-string corpus rows while keeping
    # the selected output at exactly sample_size complete documents.
    candidate_count = min(total_rows, sample_size * 4)
    selected_global_rows = random.Random(seed).sample(range(total_rows), candidate_count)
    selected_by_source: dict[Path, list[tuple[int, int]]] = {
        source["path"]: [] for source in sources
    }
    for selection_rank, global_row in enumerate(selected_global_rows):
        for source in sources:
            if source["global_start"] <= global_row < source["global_end"]:
                selected_by_source[source["path"]].append(
                    (global_row - source["global_start"], selection_rank)
                )
                break
        else:
            raise RuntimeError(f"sampled row is outside corpus bounds: {global_row}")

    sampled_by_rank: dict[int, ComparisonSample] = {}
    for source in sources:
        path = source["path"]
        selected = sorted(selected_by_source[path])
        if not selected:
            continue
        cursor = 0
        for local_row, text in enumerate(iter_evaluation_documents(path)):
            if local_row != selected[cursor][0]:
                continue
            if isinstance(text, str) and text and not text.isspace():
                sampled_by_rank[selected[cursor][1]] = ComparisonSample(text, path, local_row + 1)
            cursor += 1
            if cursor == len(selected):
                break

    samples = [sampled_by_rank[selection_rank] for selection_rank in sorted(sampled_by_rank)][
        :sample_size
    ]
    if len(samples) != sample_size:
        raise ValueError(
            "comparison corpus did not provide enough non-empty string rows: "
            f"found={len(samples)}, requested={sample_size}, "
            f"candidate_rows={candidate_count}"
        )
    return samples


def _display_token_bytes(piece: bytes) -> str:
    try:
        return piece.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"\\x{byte:02x}" for byte in piece)


def _bpe_segmentation(tokenizer, text: str) -> tuple[list[str], tuple[int, ...]]:
    token_ids = tokenizer.encode_ordinary(text)
    token_bytes = [tokenizer.decode_single_token_bytes(token_id) for token_id in token_ids]
    encoded = text.encode("utf-8")
    if b"".join(token_bytes) != encoded:
        raise RuntimeError("BPE token pieces do not reconstruct the complete input text")
    boundaries = []
    cursor = 0
    for piece in token_bytes:
        cursor += len(piece)
        boundaries.append(cursor)
    return [_display_token_bytes(piece) for piece in token_bytes], tuple(boundaries)


def _comparison_csv_row(
    sample_index: int,
    sample: ComparisonSample,
    *,
    candidate_tokenizer,
    qwen3_tokenizer,
) -> dict[str, str | int | bool]:
    candidate_pieces, candidate_boundaries = _bpe_segmentation(
        candidate_tokenizer,
        sample.text,
    )
    qwen3_pieces, qwen3_boundaries = _bpe_segmentation(
        qwen3_tokenizer,
        sample.text,
    )
    candidate_qwen3_equal = candidate_boundaries == qwen3_boundaries
    return {
        "样本序号": sample_index,
        "语句": sample.text,
        "本地BPE": json.dumps(candidate_pieces, ensure_ascii=False, separators=(",", ":")),
        "QWEN3": json.dumps(qwen3_pieces, ensure_ascii=False, separators=(",", ":")),
        "本地BPE_token数": len(candidate_pieces),
        "QWEN3_token数": len(qwen3_pieces),
        "本地BPE_QWEN3分词边界一致": candidate_qwen3_equal,
        "完整分词": True,
        "原始字符数": len(sample.text),
        "来源文件": str(sample.source_path),
        "来源行号": sample.source_row_number,
    }


def write_comparison_csv(
    output_path: str | Path,
    samples: list[ComparisonSample],
    *,
    candidate_tokenizer,
    qwen3_tokenizer,
    sample_seed: int,
    overwrite: bool = False,
) -> dict[str, object]:
    output_path = Path(output_path).expanduser()
    counters: dict[str, int] = {
        "local_qwen3_boundary_equal_rows": 0,
        "local_tokens": 0,
        "qwen3_tokens": 0,
    }
    buffer = io.StringIO(newline="")
    writer: csv.DictWriter[str] = csv.DictWriter(
        buffer,
        fieldnames=COMPARISON_CSV_COLUMNS,
    )
    writer.writeheader()
    for sample_index, sample in enumerate(samples, start=1):
        row = _comparison_csv_row(
            sample_index,
            sample,
            candidate_tokenizer=candidate_tokenizer,
            qwen3_tokenizer=qwen3_tokenizer,
        )
        writer.writerow(row)
        counters["local_qwen3_boundary_equal_rows"] += int(row["本地BPE_QWEN3分词边界一致"])
        counters["local_tokens"] += int(row["本地BPE_token数"])
        counters["qwen3_tokens"] += int(row["QWEN3_token数"])
    csv_bytes = buffer.getvalue().encode("utf-8-sig")
    atomic_write_bytes(output_path, csv_bytes, overwrite=overwrite)
    digest = hashlib.sha256(csv_bytes).hexdigest()
    return {
        "enabled": True,
        "path": str(output_path.resolve()),
        "rows": len(samples),
        "sample_seed": sample_seed,
        "sampling": "uniform_without_replacement_over_manifest_rows",
        "complete_document_tokenization": True,
        "token_lists_truncated": False,
        **counters,
        "size_bytes": len(csv_bytes),
        "sha256": digest,
    }


def _summary_by_group(summary_rows):
    return {row["group"]: row for row in summary_rows}


def reserved_token_pollution(tokenizer):
    control_ids = set(tokenizer.get_control_token_ids())
    failures = []
    for token in TOKENIZER_ADDED_TOKENS:
        # Qwen3 recognizes AddedToken spellings atomically by default. This
        # separate safety check verifies that the explicit payload/ordinary path
        # remains available for untrusted corpus or user text.
        ids = tokenizer.encode_ordinary(f"prefix {token} suffix")
        leaked = sorted(set(ids) & control_ids)
        if leaked:
            failures.append({"token": token, "leaked_control_ids": leaked})
    return {
        "ok": not failures,
        "failures": failures,
    }


def _byte_level_reverse_alphabet():
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(ord("¡"), ord("¬") + 1))
    visible += list(range(ord("®"), ord("ÿ") + 1))
    encoded = list(visible)
    extra = 0
    for byte_value in range(256):
        if byte_value not in visible:
            visible.append(byte_value)
            encoded.append(256 + extra)
            extra += 1
    return {
        chr(codepoint): byte_value for byte_value, codepoint in zip(visible, encoded, strict=True)
    }


def load_qwen3_reference(tokenizer_json: str):
    return _load_qwen3_reference_with_identity(tokenizer_json)[0]


def _load_qwen3_reference_with_identity(tokenizer_json: str):
    path = Path(tokenizer_json).expanduser().resolve()
    data, identity = stable_file_snapshot(path)
    payload = strict_json_loads(data, source=path)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    pretokenizer = payload.get("pre_tokenizer", {}).get("pretokenizers", [])
    try:
        split_pattern = pretokenizer[0]["pattern"]["Regex"]
        byte_level = pretokenizer[1]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(
            f"{path} does not contain the expected Qwen3 Split + ByteLevel pre-tokenizer"
        ) from exc
    if split_pattern != SPLIT_PATTERN:
        raise ValueError(f"{path} Qwen3 split pattern differs from the project contract")
    if byte_level != {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }:
        raise ValueError(f"{path} has unsupported Qwen3 ByteLevel settings")
    model = payload.get("model", {})
    if model.get("type") != "BPE" or not isinstance(model.get("vocab"), dict):
        raise ValueError(f"{path} must contain a BPE vocabulary")
    expected_model_options = {
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": "",
        "end_of_word_suffix": "",
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": False,
    }
    mismatched_options = {
        key: model.get(key)
        for key, expected in expected_model_options.items()
        if model.get(key) != expected
    }
    if mismatched_options:
        raise ValueError(f"{path} has unsupported Qwen3 BPE options: {mismatched_options}")
    reverse = _byte_level_reverse_alphabet()
    mergeable_ranks = {}
    for token, rank in model["vocab"].items():
        try:
            token_bytes = bytes(reverse[char] for char in token)
        except KeyError as exc:
            raise ValueError(f"{path} vocabulary contains a non-ByteLevel character") from exc
        mergeable_ranks[token_bytes] = rank
    added_rows = payload.get("added_tokens", [])
    if [item.get("content") for item in added_rows] != list(TOKENIZER_ADDED_TOKENS):
        raise ValueError(f"{path} added-token order differs from the project Qwen3 contract")
    structural = set(TOKENIZER_SPECIAL_TOKENS)
    for index, item in enumerate(added_rows):
        expected = {
            "id": len(mergeable_ranks) + index,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": item["content"] in structural,
        }
        mismatch = {key: item.get(key) for key, value in expected.items() if item.get(key) != value}
        if mismatch:
            raise ValueError(
                f"{path} added token {item['content']!r} differs from Qwen3: {mismatch}"
            )
    added_tokens = {item["content"]: item["id"] for item in added_rows}
    encoding = tiktoken.Encoding(
        name="qwen3-reference",
        pat_str=split_pattern,
        mergeable_ranks=mergeable_ranks,
        special_tokens=added_tokens,
    )
    return RustBPETokenizer(encoding), identity["sha256"]


def evaluate_tokenizer_instance(
    tokenizer, source: str, eval_texts: list[EvalText], *, check_pollution=False
):
    evaluated = [evaluate_text_with_ids(tokenizer, item) for item in eval_texts]
    rows = [row for row, _ids in evaluated]
    token_diagnostics = token_fragment_diagnostics(
        tokenizer,
        [(item, ids) for item, (_row, ids) in zip(eval_texts, evaluated, strict=True)],
    )
    return {
        "tokenizer_source": str(Path(source).resolve()),
        "vocab_size": tokenizer.get_vocab_size(),
        "invariants": {
            "roundtrip": "fail_fast",
            "non_empty_tokenization": "fail_fast",
        },
        "rows": rows,
        "summary": summarize(rows),
        **token_diagnostics,
        "reserved_token_pollution": (
            reserved_token_pollution(tokenizer)
            if check_pollution
            else {"ok": True, "failures": [], "not_checked": True}
        ),
    }


def evaluate_tokenizer(tokenizer_dir: str, eval_texts: list[EvalText]):
    tokenizer = load_tokenizer_from_dir(tokenizer_dir)[0]
    return evaluate_tokenizer_instance(tokenizer, tokenizer_dir, eval_texts, check_pollution=True)


def compression_comparison(candidate_summary, baseline_summary):
    candidate = _summary_by_group(candidate_summary)
    baseline = _summary_by_group(baseline_summary)
    rows = []
    for group in sorted(set(candidate) & set(baseline)):
        baseline_cpt = baseline[group]["chars_per_token"]
        candidate_cpt = candidate[group]["chars_per_token"]
        rows.append(
            {
                "group": group,
                "candidate_chars_per_token": candidate_cpt,
                "baseline_chars_per_token": baseline_cpt,
                "relative_compression": candidate_cpt / baseline_cpt if baseline_cpt else None,
            }
        )
    return rows


def build_checks(candidate_report, thresholds: GateThresholds):
    group_summary = _summary_by_group(candidate_report["summary"])
    checks = {
        "reserved_token_pollution": candidate_report["reserved_token_pollution"]["ok"],
    }
    if thresholds.max_base_byte_token_rate < 1.0:
        checks["base_byte_token_rate"] = (
            candidate_report["base_byte_tokens"]["rate"] <= thresholds.max_base_byte_token_rate
        )
    if thresholds.max_utf8_fragment_token_rate < 1.0:
        checks["utf8_fragment_token_rate"] = (
            candidate_report["utf8_fragment_tokens"]["rate"]
            <= thresholds.max_utf8_fragment_token_rate
        )
    if (
        thresholds.max_zh_utf8_fragment_token_rate is not None
        and thresholds.max_zh_utf8_fragment_token_rate < 1.0
    ):
        zh_fragments = candidate_report["utf8_fragment_tokens"]["by_group"].get("zh")
        checks["zh_utf8_fragment_token_rate"] = (
            zh_fragments is not None
            and zh_fragments["rate"] <= thresholds.max_zh_utf8_fragment_token_rate
        )
    group_thresholds = {
        "zh": thresholds.min_zh_chars_per_token,
        "en": thresholds.min_en_chars_per_token,
        "code": thresholds.min_code_chars_per_token,
        "math": thresholds.min_math_chars_per_token,
    }
    for group, minimum in group_thresholds.items():
        metric = "han_chars_per_token" if group == "zh" else "chars_per_token"
        checks[f"{group}_{metric}_min"] = group in group_summary and group_summary[group][metric] >= minimum

    return checks


def build_threshold_enforcement(thresholds: GateThresholds):
    return {
        "zh_han_chars_per_token_min": True,
        "en_chars_per_token_min": True,
        "code_chars_per_token_min": True,
        "math_chars_per_token_min": True,
        "base_byte_token_rate": thresholds.max_base_byte_token_rate < 1.0,
        "utf8_fragment_token_rate": thresholds.max_utf8_fragment_token_rate < 1.0,
        "zh_utf8_fragment_token_rate": (
            thresholds.max_zh_utf8_fragment_token_rate is not None
            and thresholds.max_zh_utf8_fragment_token_rate < 1.0
        ),
        "qwen3_relative_compression": thresholds.min_qwen3_relative_compression is not None,
    }


def main(argv=None):
    args = parse_args(argv)
    tokenizer_dir = resolve_tokenizer_dir(
        args.tokenizer_dir or None, tokenizer_type=args.tokenizer_type
    )
    tokenizer_dir = str(Path(tokenizer_dir).resolve())

    manifest_eval_texts = []
    manifest_input_paths = []
    if args.eval_manifest:
        manifest_eval_texts, manifest_input_paths = _load_manifest_eval_texts_and_paths(
            args.eval_manifest,
            max_chars_per_set=args.max_chars_per_set,
            seed=args.eval_seed,
        )
    corpus_groups = {item.group for item in manifest_eval_texts}
    eval_texts = [item for item in FIXED_EVAL_TEXTS if item.group not in corpus_groups]
    eval_texts.extend(manifest_eval_texts)

    if args.output or args.comparison_csv:
        paths: dict[str, str | Path] = {
            "tokenizer directory": tokenizer_dir,
        }
        if args.output:
            paths["report output"] = args.output
        if args.comparison_csv:
            paths["comparison CSV output"] = args.comparison_csv
        tokenizer_path = Path(tokenizer_dir)
        if tokenizer_path.is_dir():
            for index, path in enumerate(sorted(tokenizer_path.iterdir())):
                if path.is_file():
                    paths[f"tokenizer input file {index}"] = path
        if args.qwen3_tokenizer_json:
            paths["Qwen3 tokenizer JSON"] = args.qwen3_tokenizer_json
        for index, path in enumerate(manifest_input_paths):
            paths[f"evaluation manifest input {index}"] = path
        ensure_distinct_paths(paths)
        if args.output:
            validate_output_target(args.output, overwrite=args.overwrite)
        if args.comparison_csv:
            validate_output_target(args.comparison_csv, overwrite=args.overwrite)

    tokenizer, _ = load_tokenizer_from_dir(tokenizer_dir)
    candidate_report = evaluate_tokenizer_instance(tokenizer, tokenizer_dir, eval_texts, check_pollution=True)
    candidate_report.update(
        tokenizer_fingerprint=tokenizer.semantic_fingerprint,
        tokenizer_type=tokenizer.tokenizer_type,
        tokenizer_metadata_fingerprint=tokenizer.sidecar_identity["files"]["tokenizer_meta.json"]["sha256"],
    )
    fixed_report = (
        evaluate_tokenizer_instance(tokenizer, tokenizer_dir, list(FIXED_EVAL_TEXTS), check_pollution=True)
        if manifest_eval_texts else candidate_report
    )

    thresholds = GateThresholds(
        min_zh_chars_per_token=args.min_zh_chars_per_token,
        min_en_chars_per_token=args.min_en_chars_per_token,
        min_code_chars_per_token=args.min_code_chars_per_token,
        min_math_chars_per_token=args.min_math_chars_per_token,
        max_base_byte_token_rate=args.max_base_byte_token_rate,
        max_utf8_fragment_token_rate=args.max_utf8_fragment_token_rate,
        max_zh_utf8_fragment_token_rate=args.max_zh_utf8_fragment_token_rate,
        min_qwen3_relative_compression=args.min_qwen3_relative_compression,
    )
    checks = build_checks(candidate_report, thresholds)
    threshold_enforcement = build_threshold_enforcement(thresholds)
    if args.roundtrip_only:
        checks = {"reserved_token_pollution": checks["reserved_token_pollution"]}
        threshold_enforcement = dict.fromkeys(threshold_enforcement, False)
    chinese_documents = {item.text for item in manifest_eval_texts if item.group == "zh"}
    chinese_han_chars = sum(map(count_han_chars, chinese_documents))
    if not args.roundtrip_only:
        checks["independent_zh_documents_min"] = len(chinese_documents) >= args.min_zh_documents
        checks["independent_zh_han_chars_min"] = chinese_han_chars >= args.min_zh_han_chars
    if args.expected_vocab_size is not None:
        checks["expected_vocab_size"] = candidate_report["vocab_size"] == args.expected_vocab_size
    math_context = math_context_report(tokenizer) if args.require_math_context else None
    if math_context is not None:
        checks["math_context"] = math_context["ok"]
    qwen3_report = None
    qwen3_comparison = []
    qwen3 = None
    qwen3_source_fingerprint = None
    if args.qwen3_tokenizer_json:
        qwen3, qwen3_source_fingerprint = _load_qwen3_reference_with_identity(args.qwen3_tokenizer_json)
        qwen3_report = evaluate_tokenizer_instance(qwen3, args.qwen3_tokenizer_json, eval_texts)
        qwen3_report["source_fingerprint"] = qwen3_source_fingerprint
        qwen3_comparison = compression_comparison(
            candidate_report["summary"], qwen3_report["summary"]
        )
        if not args.roundtrip_only and thresholds.min_qwen3_relative_compression is not None:
            checks["qwen3_relative_compression"] = bool(qwen3_comparison) and all(
                row["relative_compression"] is not None
                and row["relative_compression"] >= thresholds.min_qwen3_relative_compression
                for row in qwen3_comparison
            )

    comparison_csv = {"enabled": False}
    if args.comparison_csv:
        comparison_samples = sample_comparison_documents(
            manifest_input_paths[1:],
            sample_size=args.comparison_sample_size,
            seed=args.comparison_seed,
        )
        comparison_csv = write_comparison_csv(
            args.comparison_csv,
            comparison_samples,
            candidate_tokenizer=tokenizer,
            qwen3_tokenizer=qwen3,
            sample_seed=args.comparison_seed,
            overwrite=args.overwrite,
        )
    evaluation_config = {
        "mode": "roundtrip_only" if args.roundtrip_only else "corpus_gate",
        "eval_seed": args.eval_seed,
        "max_chars_per_set": args.max_chars_per_set,
        "min_zh_documents": args.min_zh_documents,
        "min_zh_han_chars": args.min_zh_han_chars,
        "expected_vocab_size": args.expected_vocab_size,
        "require_math_context": args.require_math_context,
        "qwen3_source_fingerprint": qwen3_source_fingerprint,
        "comparison_sampling": (
            {"seed": args.comparison_seed, "documents": args.comparison_sample_size}
            if args.comparison_csv else None
        ),
        "thresholds": thresholds.__dict__,
    }
    report = {
        "schema": REPORT_SCHEMA,
        "ok": all(checks.values()),
        "fixed_probe_pass": fixed_report["reserved_token_pollution"]["ok"],
        "corpus_gate_pass": None if args.roundtrip_only else all(checks.values()),
        "evaluation_config": evaluation_config,
        "evaluation_config_fingerprint": canonical_json_sha256(evaluation_config),
        "independent_corpus": {"groups": sorted(corpus_groups), "zh_documents": len(chinese_documents),
                               "zh_han_chars": chinese_han_chars},
        "fixed_probe_summary": fixed_report["summary"],
        "math_context": math_context,
        "checks": checks,
        "thresholds": thresholds.__dict__,
        "threshold_enforcement": threshold_enforcement,
        "evaluation_data_fingerprint": evaluation_data_fingerprint(eval_texts),
        "candidate": candidate_report,
        "qwen3_reference": qwen3_report,
        "qwen3_comparison": qwen3_comparison,
        "comparison_csv": comparison_csv,
    }
    report["report_fingerprint"] = canonical_report_fingerprint(report)
    print(
        json.dumps(
            {
                "ok": report["ok"],
                "checks": checks,
                "thresholds": report["thresholds"],
                "threshold_enforcement": threshold_enforcement,
                "summary": candidate_report["summary"],
                "qwen3_comparison": qwen3_comparison,
                "comparison_csv": comparison_csv,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    if args.output:
        atomic_write_json(args.output, report, pretty=True, overwrite=args.overwrite)
    return report


def cli_main(argv=None):
    return 0 if main(argv)["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
