"""Qwen3-compatible BPE front end with local Rust-trained merge ranks."""

import copy
import json
import os
import struct
import unicodedata
from collections import Counter
from collections.abc import Collection
from functools import lru_cache
from typing import Any, cast

import regex as unicode_regex
import tiktoken

from nanochat.chat_protocol import ChatProtocolMixin
from nanochat.fingerprints import (
    TOKENIZER_SIDECAR_IDENTITY_SCHEMA,
    require_unchanged_file_snapshot,
    snapshot_tokenizer_sidecars,
    stable_file_snapshot,
)
from nanochat.jieba_pretokenizer import (
    JIEBA_PRETOKENIZER,
    JIEBA_TRAINING_BOUNDARY,
    JiebaSegmenter,
    jieba_pretokenizer_contract,
)
from nanochat.text import TOKENIZER_RESERVED_STRINGS

# Qwen3 protocol token strings. Their order and AddedToken descriptors match
# Qwen3, while ids are assigned after merge ranks learned from the local corpus.
TOKENIZER_CHATML_SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
)
TOKENIZER_SPECIAL_TOKENS = (
    *TOKENIZER_CHATML_SPECIAL_TOKENS,
)
TOKENIZER_FIM_ADDED_TOKENS = (
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
)
TOKENIZER_REPO_ADDED_TOKENS = (
    "<|repo_name|>",
    "<|file_sep|>",
)
TOKENIZER_REASONING_ADDED_TOKENS = (
    "<think>",
    "</think>",
)
TOKENIZER_ORDINARY_ADDED_TOKENS = (
    *TOKENIZER_FIM_ADDED_TOKENS,
    *TOKENIZER_REPO_ADDED_TOKENS,
    *TOKENIZER_REASONING_ADDED_TOKENS,
)
TOKENIZER_ADDED_TOKENS = (
    *TOKENIZER_SPECIAL_TOKENS,
    *TOKENIZER_ORDINARY_ADDED_TOKENS,
)
if TOKENIZER_ADDED_TOKENS != TOKENIZER_RESERVED_STRINGS:
    raise RuntimeError("tokenizer added tokens and corpus-cleaning reserved strings must match")

TOKENIZER_ADDED_TOKEN_GROUPS = {
    "chatml": TOKENIZER_CHATML_SPECIAL_TOKENS,
    "fim": TOKENIZER_FIM_ADDED_TOKENS,
    "repo": TOKENIZER_REPO_ADDED_TOKENS,
    "reasoning": TOKENIZER_REASONING_ADDED_TOKENS,
}
TOKENIZER_ADDED_TOKEN_ROLES = {
    token: group for group, tokens in TOKENIZER_ADDED_TOKEN_GROUPS.items() for token in tokens
}
if set(TOKENIZER_ADDED_TOKEN_ROLES) != set(TOKENIZER_ADDED_TOKENS):
    raise RuntimeError("Qwen3 added-token role map must cover every added token")

# Canonical Qwen3 pretokenization regex. ``\p{N}`` isolates every Unicode
# numeric character globally,
# while consecutive non-letter symbols stay in one pretoken and may still be
# merged by BPE (for example ``<=`` or ``**``).
QWEN3_SPLIT_PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
SPLIT_PATTERN = QWEN3_SPLIT_PATTERN
JIEBA_TRAINING_SPLIT_PATTERN = r"""\x00|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\x00\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\x00\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

QWEN3_PRETOKENIZER = "qwen3"
SUPPORTED_PRETOKENIZERS = frozenset((QWEN3_PRETOKENIZER, JIEBA_PRETOKENIZER))
NFC_TEXT_NORMALIZATION = "nfc"
BYTE_VOCAB_SIZE = 256
MAX_U32 = (1 << 32) - 1
MAX_U64 = (1 << 64) - 1
TOKEN_BYTES_FILE = "token_bytes.i32le"
TOKEN_BYTES_FORMAT = "little_endian_int32_v1"
TOKENIZER_METADATA_SCHEMA = "nanochat.tokenizer.v4"
TOKENIZER_DEFAULT_SLOT = "tokenizer"


def _require_sidecar_identity_unchanged(sidecar_identity):
    """Re-authenticate every file bound to a tokenizer before returning a bundle."""
    if (
        not isinstance(sidecar_identity, dict)
        or sidecar_identity.get("schema") != TOKENIZER_SIDECAR_IDENTITY_SCHEMA
        or not isinstance(sidecar_identity.get("files"), dict)
    ):
        raise RuntimeError("tokenizer has no valid authenticated sidecar identity")
    files = sidecar_identity["files"]
    for filename, identity in files.items():
        if not isinstance(filename, str) or not isinstance(identity, dict):
            raise RuntimeError("tokenizer sidecar identity contains invalid file records")
        path = identity.get("path")
        if not isinstance(path, str) or not path:
            raise RuntimeError("tokenizer sidecar identity contains an invalid path")
        require_unchanged_file_snapshot(path, identity)


def _validate_base_byte_ranks(mergeable_ranks, *, source):
    """Require the canonical byte fallback contract at ranks 0..255."""
    if len(mergeable_ranks) < BYTE_VOCAB_SIZE:
        raise ValueError(
            f"{source} must contain all {BYTE_VOCAB_SIZE} single-byte base tokens; "
            f"found only {len(mergeable_ranks)} mergeable ranks"
        )
    for byte_value in range(BYTE_VOCAB_SIZE):
        token = bytes((byte_value,))
        actual_rank = mergeable_ranks.get(token)
        if actual_rank != byte_value:
            raise ValueError(
                f"{source} base byte rank mismatch for 0x{byte_value:02x}: "
                f"expected rank {byte_value}, got {actual_rank!r}"
            )


def split_pattern_for_pretokenizer(pretokenizer):
    if pretokenizer == QWEN3_PRETOKENIZER:
        return QWEN3_SPLIT_PATTERN
    if pretokenizer == JIEBA_PRETOKENIZER:
        return JIEBA_TRAINING_SPLIT_PATTERN
    raise ValueError(
        f"Unsupported tokenizer pretokenizer {pretokenizer!r}; "
        f"expected one of {sorted(SUPPORTED_PRETOKENIZERS)!r}"
    )


def expected_pretokenizer_contract(pretokenizer):
    """Return the exact preprocessing identity stored with every tokenizer."""
    if pretokenizer == QWEN3_PRETOKENIZER:
        return {
            "schema": "nanochat.qwen3_regex_contract.v1",
            "algorithm": QWEN3_PRETOKENIZER,
            "normalization": NFC_TEXT_NORMALIZATION,
            "regex_pattern": QWEN3_SPLIT_PATTERN,
            "training_split_pattern": QWEN3_SPLIT_PATTERN,
            "output_stage": "bpe_mergeable_ranks",
        }
    if pretokenizer == JIEBA_PRETOKENIZER:
        return {
            **jieba_pretokenizer_contract(
                regex_pattern=QWEN3_SPLIT_PATTERN,
                training_split_pattern=JIEBA_TRAINING_SPLIT_PATTERN,
            ),
            "normalization": NFC_TEXT_NORMALIZATION,
        }
    raise ValueError(
        f"Unsupported tokenizer pretokenizer {pretokenizer!r}; "
        f"expected one of {sorted(SUPPORTED_PRETOKENIZERS)!r}"
    )


def validate_text_tokenizer_contract(
    split_pattern,
    normalization,
    pretokenizer,
):
    """Require one explicit, reproducible normalizer/pretokenizer contract."""
    expected = {
        "split_pattern": split_pattern_for_pretokenizer(pretokenizer),
        "normalization": NFC_TEXT_NORMALIZATION,
        "pretokenizer": pretokenizer,
    }
    actual = {
        "split_pattern": split_pattern,
        "normalization": normalization,
        "pretokenizer": pretokenizer,
    }
    mismatches = {
        name: (actual[name], wanted) for name, wanted in expected.items() if actual[name] != wanted
    }
    if mismatches:
        details = ", ".join(
            f"{name}={value!r}, expected {wanted!r}" for name, (value, wanted) in mismatches.items()
        )
        contract_name = (
            "Qwen3 text tokenizer contract"
            if pretokenizer == QWEN3_PRETOKENIZER
            else "Text tokenizer contract"
        )
        raise ValueError(f"{contract_name} mismatch: {details}")


def normalize_tokenizer_text(text):
    """Apply the tokenizer's fixed NFC text-normalization contract."""
    if not isinstance(text, str):
        raise ValueError(f"Tokenizer text must be str, got {type(text).__name__}")
    return unicodedata.normalize("NFC", text)


def text_pretokenize(text):
    """Return the exact Qwen3-regex Pretokens for audit and tests.

    Pretokens are hard BPE boundaries: adjacent bytes are counted only inside
    each returned string. The full-coverage check prevents an unsupported regex
    change from silently dropping input characters.
    """
    normalized = normalize_tokenizer_text(text)
    pieces = tuple(
        match.group(0) for match in unicode_regex.finditer(QWEN3_SPLIT_PATTERN, normalized)
    )
    reconstructed = "".join(pieces)
    if reconstructed != normalized:
        raise ValueError(
            "Qwen3 pretokenizer did not cover the normalized input exactly: "
            f"expected {normalized!r}, reconstructed {reconstructed!r}"
        )
    return pieces


def jieba_text_pretokenize(text, *, segmenter=None):
    """Apply precise Jieba only after the canonical regex has made its boundaries."""
    if segmenter is None:
        segmenter = JiebaSegmenter()
    if not isinstance(segmenter, JiebaSegmenter):
        raise TypeError("segmenter must be a JiebaSegmenter")
    return segmenter.segment_pretokens(text_pretokenize(text))


def initial_byte_pair_counts(texts):
    """Count adjacent raw-byte pairs inside Qwen3 Pretokens only.

    Keys are two-byte ``bytes`` values, for example ``bytes.fromhex('8F E8')``.
    Equal Pretokens are aggregated first and their internal pairs are weighted
    by occurrence count, matching RustBPE/Hugging Face BPE trainer semantics.
    """
    if isinstance(texts, str):
        texts = (texts,)
    pretoken_counts = Counter()
    for text in texts:
        pretoken_counts.update(text_pretokenize(text))

    pair_counts = Counter()
    for pretoken, frequency in pretoken_counts.items():
        raw = pretoken.encode("utf-8")
        for index in range(len(raw) - 1):
            pair_counts[raw[index : index + 2]] += frequency
    return pair_counts


@lru_cache(maxsize=1)
def validate_text_pretokenizer_behavior():
    """Fail closed during training if regex or precise-Jieba boundaries drift."""
    repeated = "小苹果" * 4
    expected_pretokens = {
        "小苹果": ("小苹果",),
        "小 苹果": ("小", " 苹果"),
        repeated: (repeated,),
        "358+467": ("3", "5", "8", "+", "4", "6", "7"),
    }
    for text, expected in expected_pretokens.items():
        actual = text_pretokenize(text)
        if actual != expected:
            raise RuntimeError(
                "Qwen3 pretokenizer behavior mismatch for "
                f"{text!r}: expected {expected!r}, got {actual!r}"
            )

    repeated_pairs = initial_byte_pair_counts(repeated)
    spaced_pairs = initial_byte_pair_counts("小 苹果 苹果 苹果 苹果")
    expected_counts = {
        "continuous 8F-E8": (repeated_pairs, bytes.fromhex("8F E8"), 4),
        "continuous 9C-E5": (repeated_pairs, bytes.fromhex("9C E5"), 3),
        "continuous E4-B8": (repeated_pairs, bytes.fromhex("E4 B8"), 0),
        "spaced 8F-20": (spaced_pairs, bytes.fromhex("8F 20"), 0),
        "spaced 20-E8": (spaced_pairs, bytes.fromhex("20 E8"), 4),
    }
    for name, (counts, pair, expected) in expected_counts.items():
        actual = counts[pair]
        if actual != expected:
            raise RuntimeError(
                f"Qwen3 initial byte-pair contract mismatch for {name}: "
                f"expected {expected}, got {actual}"
            )

    segmenter = JiebaSegmenter()
    expected_jieba_pretokens = {
        "南京市长江大桥": ("南京市", "长江大桥"),
        "研究生命起源": ("研究", "生命", "起源"),
        "GPT模型358": ("GPT", "模型", "3", "5", "8"),
        "我们A股上涨": ("我们", "A股", "上涨"),
    }
    for text, expected in expected_jieba_pretokens.items():
        actual = jieba_text_pretokenize(text, segmenter=segmenter)
        if actual != expected:
            raise RuntimeError(
                "Qwen3-regex-to-Jieba behavior mismatch for "
                f"{text!r}: expected {expected!r}, got {actual!r}"
            )
    return True


def iter_tokenizer_training_text(text_iterator):
    """NFC-normalize already-clean corpus documents before BPE training."""
    for text in text_iterator:
        yield normalize_tokenizer_text(text)


MATH_ASCII_DIGITS = "0123456789"
MATH_FULLWIDTH_DIGITS = "０１２３４５６７８９"
MATH_ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
MATH_EASTERN_ARABIC_INDIC_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
MATH_SUPER_SUB_NUMBERS = "⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁺⁻⁼₊₋₌"
MATH_ASCII_SYMBOLS = "+-*/=^%.,:;()[]{}<>!|&_\\?$"
MATH_COMMON_UNICODE_SYMBOLS = "×÷±∓√∛∜∑∏∫∮∂∇∞≈≠≤≥∝∈∉∋∩∪⊂⊆⊃⊇∀∃∄∧∨¬⇒⇔→←↔·⋅∘⊕⊗⊥∥∠°′″"
MATH_EXTENDED_UNICODE_SYMBOLS = (
    "−∕⁄≡≢≅≃≪≫≔≜∅∴∵∎⌈⌉⌊⌋∣∤‖‰‱＋－＊／＝％＜＞（）［］｛｝，．：；！¥￥€£¢℃℉"
)
MATH_LETTER_SYMBOLS = "ℕℤℚℝℂℵℏℓπαβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΦΨΩ"
# Math diagnostics check how well the canonical project runtime preserves atomic
# characters inside detected mathematical spans.
MATH_ATOMIC_REQUIRED_CHARACTERS = "".join(
    dict.fromkeys(
        MATH_ASCII_DIGITS
        + MATH_FULLWIDTH_DIGITS
        + MATH_ARABIC_INDIC_DIGITS
        + MATH_EASTERN_ARABIC_INDIC_DIGITS
        + MATH_ASCII_SYMBOLS
        + MATH_COMMON_UNICODE_SYMBOLS
        + MATH_EXTENDED_UNICODE_SYMBOLS
        + MATH_SUPER_SUB_NUMBERS
    )
)
MATH_CONTEXT_REQUIRED_CHARACTERS = "".join(
    dict.fromkeys(MATH_ATOMIC_REQUIRED_CHARACTERS + MATH_LETTER_SYMBOLS)
)
MATH_ATOMIC_PROBES = (
    MATH_ASCII_DIGITS,
    MATH_FULLWIDTH_DIGITS,
    MATH_ARABIC_INDIC_DIGITS,
    MATH_EASTERN_ARABIC_INDIC_DIGITS,
    MATH_ASCII_SYMBOLS,
    MATH_COMMON_UNICODE_SYMBOLS,
    MATH_EXTENDED_UNICODE_SYMBOLS,
    MATH_SUPER_SUB_NUMBERS,
    "3.14<=10",
    "2**10//4!=3",
    "∑₀⁹+√9≈∞",
)
_MATH_CONTEXT_REQUIRED_SET = frozenset(MATH_CONTEXT_REQUIRED_CHARACTERS)

# Unicode Han blocks used by corpus classification and evaluation. Keep this
# independent of the tokenizer regex engine so data checks remain lightweight.
HAN_CODEPOINT_RANGES = (
    (0x3400, 0x4DBF),  # Extension A
    (0x4E00, 0x9FFF),  # Unified Ideographs
    (0xF900, 0xFAFF),  # Compatibility Ideographs
    (0x20000, 0x2A6DF),  # Extension B
    (0x2A700, 0x2B73F),  # Extension C
    (0x2B740, 0x2B81F),  # Extension D
    (0x2B820, 0x2CEAF),  # Extension E
    (0x2CEB0, 0x2EBEF),  # Extension F
    (0x2EBF0, 0x2EE5F),  # Extension I
    (0x2F800, 0x2FA1F),  # Compatibility Supplement
    (0x30000, 0x3134F),  # Extension G
    (0x31350, 0x323AF),  # Extension H
)


def is_han_char(char):
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError("is_han_char expects exactly one Unicode character")
    codepoint = ord(char)
    return any(start <= codepoint <= end for start, end in HAN_CODEPOINT_RANGES)


def count_han_chars(text):
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return sum(is_han_char(char) for char in text)


def _math_atomic_probe_row(tokenizer, text):
    """Diagnose whether required characters stay atomic inside one probe."""
    normalized = tokenizer.normalize_text(text)
    token_ids = tokenizer.encode_ordinary(normalized)
    token_pieces = [tokenizer.decode_single_token_bytes(token_id) for token_id in token_ids]
    encoded = normalized.encode("utf-8")
    if b"".join(token_pieces) != encoded:
        return {
            "text": text,
            "normalized_text": normalized,
            "token_ids": token_ids,
            "atomic": False,
            "target_characters": 0,
            "atomic_target_characters": 0,
            "failed_characters": [
                {
                    "char": "",
                    "codepoint": "",
                    "index": None,
                    "reason": "token byte reconstruction failed",
                }
            ],
        }

    exact_token_spans = {}
    byte_start = 0
    for token_id, piece in zip(token_ids, token_pieces, strict=True):
        byte_end = byte_start + len(piece)
        exact_token_spans[(byte_start, byte_end)] = token_id
        byte_start = byte_end

    target_count = 0
    atomic_count = 0
    failed = []
    byte_start = 0
    for index, char in enumerate(normalized):
        byte_end = byte_start + len(char.encode("utf-8"))
        if char in _MATH_CONTEXT_REQUIRED_SET:
            target_count += 1
            token_id = exact_token_spans.get((byte_start, byte_end))
            if token_id is None:
                failed.append(
                    {
                        "char": char,
                        "codepoint": f"U+{ord(char):04X}",
                        "index": index,
                    }
                )
            else:
                atomic_count += 1
        byte_start = byte_end
    return {
        "text": text,
        "normalized_text": normalized,
        "token_ids": token_ids,
        "atomic": target_count > 0 and not failed,
        "target_characters": target_count,
        "atomic_target_characters": atomic_count,
        "failed_characters": failed,
    }


def math_context_report(tokenizer):
    """Report math atom coverage without changing tokenizer encode semantics."""
    char_rows = []
    for char in MATH_CONTEXT_REQUIRED_CHARACTERS:
        ids = tokenizer.enc.encode_ordinary(char)
        atomic = len(ids) == 1 and tokenizer.decode_single_token_bytes(ids[0]) == char.encode(
            "utf-8"
        )
        char_rows.append(
            {
                "char": char,
                "codepoint": f"U+{ord(char):04X}",
                "token_ids": ids,
                "atomic": atomic,
            }
        )

    probe_rows = [_math_atomic_probe_row(tokenizer, text) for text in MATH_ATOMIC_PROBES]
    failed_characters = [row for row in char_rows if not row["atomic"]]
    failed_probes = [row for row in probe_rows if not row["atomic"]]
    return {
        "schema": "nanochat.math_context.v2",
        "ok": not failed_characters and not failed_probes,
        "required_characters": len(char_rows),
        "atomic_characters": len(char_rows) - len(failed_characters),
        "failed_characters": failed_characters,
        "probe_rows": probe_rows,
        "failed_probes": failed_probes,
    }


# -----------------------------------------------------------------------------
# Two-stage tokenizer: offline RustBPE training + frozen tiktoken runtime.
TOKENIZER_TRAINING_BACKEND = "rustbpe"
TOKENIZER_RUNTIME_BACKEND = "tiktoken"


@lru_cache(maxsize=1)
def _load_rustbpe_training_backend():
    """Load the native trainer only when a caller explicitly starts training."""
    try:
        import rustbpe
    except ImportError as exc:
        raise RuntimeError(
            "Tokenizer training requires the rustbpe package. Loading and encoding "
            "an already-trained tokenizer only requires tiktoken."
        ) from exc
    return rustbpe


class RustBPETokenizer(ChatProtocolMixin):
    """Frozen tiktoken runtime with an explicit offline RustBPE training entrypoint.

    ``train_from_iterator`` is the only stage that observes corpus frequencies
    and learns merge ranks. Constructing, loading, and encoding with an instance
    use those fixed ranks and never update tokenizer state.
    """

    def __init__(
        self,
        enc,
        *,
        normalization=NFC_TEXT_NORMALIZATION,
        pretokenizer=QWEN3_PRETOKENIZER,
        pretokenizer_contract=None,
    ):
        self.enc = enc
        self.normalization = normalization
        self.pretokenizer = pretokenizer
        self._native_training_stats = None
        self.__artifact_dir = None
        self.__semantic_fingerprint = None
        self.__sidecar_identity = None
        available_specials = getattr(enc, "_special_tokens", {})
        expected_special_names = set(TOKENIZER_ADDED_TOKENS)
        available_special_names = set(available_specials)
        if available_special_names != expected_special_names:
            raise ValueError(
                "tokenizer added-token layout mismatch: "
                f"found={sorted(available_special_names)}, "
                f"expected={sorted(expected_special_names)}"
            )
        validate_text_tokenizer_contract(
            enc._pat_str,
            self.normalization,
            self.pretokenizer,
        )
        expected_contract = expected_pretokenizer_contract(self.pretokenizer)
        if pretokenizer_contract is None:
            pretokenizer_contract = expected_contract
        if pretokenizer_contract != expected_contract:
            raise ValueError(
                "tokenizer pretokenizer_contract mismatch: "
                f"found={pretokenizer_contract!r}, expected={expected_contract!r}"
            )
        self.pretokenizer_contract = copy.deepcopy(expected_contract)
        self._jieba_segmenter = (
            JiebaSegmenter() if self.pretokenizer == JIEBA_PRETOKENIZER else None
        )
        self._atomic_added_tokens = TOKENIZER_ADDED_TOKENS
        self.bos_token_id = self.encode_special("<|endoftext|>")

    @classmethod
    def train_from_iterator(
        cls,
        text_iterator,
        vocab_size,
        *,
        memory_limit_bytes=None,
        pretokenizer=JIEBA_PRETOKENIZER,
        buffer_size=8192,
    ):
        if isinstance(text_iterator, str):
            raise ValueError("text_iterator must be an iterable of documents, not a single string")
        prepared_text_iterator = iter_tokenizer_training_text(text_iterator)
        return cls.train_from_normalized_iterator(
            prepared_text_iterator,
            vocab_size,
            memory_limit_bytes=memory_limit_bytes,
            pretokenizer=pretokenizer,
            buffer_size=buffer_size,
        )

    @classmethod
    def train_from_normalized_iterator(
        cls,
        text_iterator,
        vocab_size,
        *,
        memory_limit_bytes=None,
        pretokenizer=JIEBA_PRETOKENIZER,
        buffer_size=8192,
    ):
        """Train from corpus documents that already satisfy the fixed NFC contract."""
        if isinstance(text_iterator, str):
            raise ValueError("text_iterator must be an iterable of documents, not a single string")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ValueError("vocab_size must be an integer")
        if vocab_size > MAX_U32:
            raise ValueError(f"vocab_size must be <= {MAX_U32}, got {vocab_size}")
        added_tokens = TOKENIZER_ADDED_TOKENS
        vocab_size_no_special = vocab_size - len(added_tokens)
        if vocab_size_no_special <= BYTE_VOCAB_SIZE:
            minimum = BYTE_VOCAB_SIZE + len(added_tokens) + 1
            raise ValueError(
                "Tokenizer training requires at least one learned merge; "
                f"vocab_size must be >= {minimum}, got {vocab_size}"
            )
        if memory_limit_bytes is not None and (
            isinstance(memory_limit_bytes, bool)
            or not isinstance(memory_limit_bytes, int)
            or memory_limit_bytes <= 0
            or memory_limit_bytes > MAX_U64
        ):
            raise ValueError(f"memory_limit_bytes must be an integer in [1, {MAX_U64}] or None")
        if isinstance(buffer_size, bool) or not isinstance(buffer_size, int) or buffer_size <= 0:
            raise ValueError("buffer_size must be a positive integer")
        pattern = split_pattern_for_pretokenizer(pretokenizer)
        validate_text_tokenizer_contract(pattern, NFC_TEXT_NORMALIZATION, pretokenizer)
        # This frequency/boundary audit belongs to tokenizer training. It must
        # never run merely because an inference process loads a model.
        validate_text_pretokenizer_behavior()
        if pretokenizer == JIEBA_PRETOKENIZER:
            jieba_segmenter = JiebaSegmenter()
            training_iterator = (
                jieba_segmenter.training_text(text_pretokenize(text))
                for text in text_iterator
            )
        else:
            training_iterator = text_iterator
        # 1) train using rustbpe
        training_backend = _load_rustbpe_training_backend()
        tokenizer_type = getattr(training_backend, "Tokenizer", None)
        if not callable(tokenizer_type):
            raise RuntimeError("rustbpe training backend has no callable Tokenizer")
        tokenizer = cast(Any, tokenizer_type())
        # the special tokens are inserted later in __init__, we don't train them here
        if memory_limit_bytes is None:
            tokenizer.train_from_iterator(
                training_iterator,
                vocab_size_no_special,
                buffer_size=buffer_size,
                pattern=pattern,
            )
        else:
            try:
                tokenizer.train_from_iterator(
                    training_iterator,
                    vocab_size_no_special,
                    buffer_size=buffer_size,
                    pattern=pattern,
                    memory_limit_bytes=memory_limit_bytes,
                )
            except TypeError as exc:
                if "memory_limit_bytes" not in str(exc):
                    raise
                raise RuntimeError(
                    "The installed rustbpe extension does not expose the required "
                    "memory_limit_bytes safety control; rebuild/install the current native "
                    "extension before running tokenizer training."
                ) from exc
        try:
            raw_training_stats = tokenizer.get_last_training_stats()
        except AttributeError as exc:
            raise RuntimeError(
                "The installed rustbpe extension does not expose required training statistics; "
                "rebuild/install the current native extension."
            ) from exc
        native_training_stats = dict(raw_training_stats)
        # 2) construct the associated tiktoken encoding for inference
        pattern = tokenizer.get_pattern()
        validate_text_tokenizer_contract(pattern, NFC_TEXT_NORMALIZATION, pretokenizer)
        mergeable_ranks_list = tokenizer.get_mergeable_ranks()
        mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}
        _validate_base_byte_ranks(mergeable_ranks, source="native RustBPE vocabulary")
        if pretokenizer == JIEBA_PRETOKENIZER:
            invalid_boundary_tokens = [
                token
                for token in mergeable_ranks
                if len(token) > 1 and JIEBA_TRAINING_BOUNDARY.encode("utf-8") in token
            ]
            if invalid_boundary_tokens:
                raise RuntimeError(
                    "Jieba trainer hard boundary leaked into learned tokens: "
                    f"{invalid_boundary_tokens[:5]!r}"
                )
        tokens_offset = len(mergeable_ranks)
        special_tokens = {name: tokens_offset + i for i, name in enumerate(added_tokens)}
        enc = tiktoken.Encoding(
            name="rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,  # dict[bytes, int] (token bytes -> merge priority rank)
            special_tokens=special_tokens,  # dict[str, int] (special token name -> token id)
        )
        trained = cls(
            enc,
            normalization=NFC_TEXT_NORMALIZATION,
            pretokenizer=pretokenizer,
        )
        trained._native_training_stats = native_training_stats
        return trained

    @classmethod
    def from_directory(cls, tokenizer_dir):
        tokenizer_dir = os.path.realpath(os.fspath(tokenizer_dir))
        meta_path = os.path.join(tokenizer_dir, "tokenizer_meta.json")

        try:
            sidecars, semantic_digest, sidecar_identity = snapshot_tokenizer_sidecars(tokenizer_dir)
            special_tokens_raw = sidecars["special_tokens.json"]
            mergeable_ranks_raw = sidecars["mergeable_ranks.json"]
            metadata = sidecars["tokenizer_meta.json"]
        except ValueError as exc:
            raise ValueError(f"Invalid tokenizer sidecar JSON in {tokenizer_dir}: {exc}") from exc

        if not isinstance(metadata, dict):
            raise ValueError(f"{meta_path} must contain an object")
        pattern = metadata.get("split_pattern")
        normalization = metadata.get("normalization")
        pretokenizer = metadata.get("pretokenizer")
        pretokenizer_contract = metadata.get("pretokenizer_contract")
        if not isinstance(pattern, str):
            raise ValueError(f"{meta_path} split_pattern must be text")
        if not isinstance(normalization, str):
            raise ValueError(f"{meta_path} normalization must be text")
        if not isinstance(pretokenizer, str):
            raise ValueError(f"{meta_path} pretokenizer must be text")
        validate_text_tokenizer_contract(
            pattern,
            normalization,
            pretokenizer,
        )
        expected_contract = expected_pretokenizer_contract(pretokenizer)
        if pretokenizer_contract != expected_contract:
            raise ValueError(
                f"{meta_path} pretokenizer_contract mismatch: "
                f"found={pretokenizer_contract!r}, expected={expected_contract!r}"
            )
        required_metadata = {
            "schema": TOKENIZER_METADATA_SCHEMA,
            "vocab_source": "local_training",
            "official_vocab_imported": False,
            "training_backend": TOKENIZER_TRAINING_BACKEND,
            "runtime_backend": TOKENIZER_RUNTIME_BACKEND,
            "merge_ranks_frozen": True,
            "runtime_frequency_updates": False,
            "added_tokens": list(TOKENIZER_ADDED_TOKENS),
            "special_tokens": list(TOKENIZER_SPECIAL_TOKENS),
            "ordinary_added_tokens": list(TOKENIZER_ORDINARY_ADDED_TOKENS),
            "unicode_version": unicodedata.unidata_version,
            "add_bos_token": False,
            "bos_token": None,
            "model_bos_token": "<|endoftext|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "chat_template": "chatml",
            "roundtrip_contract": f"decode_encode_returns_{normalization}_text",
            "token_bytes_file": TOKEN_BYTES_FILE,
            "token_bytes_format": TOKEN_BYTES_FORMAT,
        }
        mismatches = {
            key: (metadata.get(key), expected)
            for key, expected in required_metadata.items()
            if metadata.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                "tokenizer metadata contract mismatch: "
                + "; ".join(
                    f"{key}={actual!r}, expected {expected!r}"
                    for key, (actual, expected) in mismatches.items()
                )
            )

        try:
            expected_special_names = set(TOKENIZER_ADDED_TOKENS)
            special_token_names = set(special_tokens_raw)
            if special_token_names != expected_special_names:
                raise ValueError(
                    "special token layout mismatch; "
                    f"found={sorted(special_token_names)}, "
                    f"expected={sorted(expected_special_names)}"
                )
            special_tokens = {}
            for token, token_id in special_tokens_raw.items():
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise TypeError(f"special token {token!r} id must be an integer")
                special_tokens[token] = token_id

            mergeable_ranks = {}
            ranks = set()
            for index, item in enumerate(mergeable_ranks_raw):
                if not isinstance(item, dict):
                    raise TypeError(f"mergeable_ranks.json item {index} must be an object")
                token_hex = item.get("token_hex")
                rank = item.get("rank")
                if not isinstance(token_hex, str) or not token_hex:
                    raise TypeError(
                        f"mergeable_ranks.json item {index} token_hex must be a non-empty string"
                    )
                if isinstance(rank, bool) or not isinstance(rank, int):
                    raise TypeError(f"mergeable_ranks.json item {index} rank must be an integer")
                token_bytes = bytes.fromhex(token_hex)
                if not token_bytes:
                    raise ValueError(
                        f"mergeable_ranks.json item {index} token_hex decodes to empty bytes"
                    )
                if token_bytes in mergeable_ranks:
                    raise ValueError(f"duplicate mergeable token at item {index}: {token_hex}")
                if rank in ranks:
                    raise ValueError(f"duplicate mergeable rank at item {index}: {rank}")
                mergeable_ranks[token_bytes] = rank
                ranks.add(rank)

            expected_ranks = set(range(len(mergeable_ranks)))
            if ranks != expected_ranks:
                raise ValueError("mergeable ranks must be contiguous integers starting at 0")
            _validate_base_byte_ranks(
                mergeable_ranks,
                source="mergeable_ranks.json",
            )
            expected_special_tokens = {
                token: len(mergeable_ranks) + index
                for index, token in enumerate(TOKENIZER_ADDED_TOKENS)
            }
            if special_tokens != expected_special_tokens:
                raise ValueError("special token ids must be contiguous and follow mergeable ranks")
            expected_vocab_size = len(mergeable_ranks) + len(expected_special_tokens)
            if metadata.get("vocab_size") != expected_vocab_size:
                raise ValueError(
                    f"metadata vocab_size must be {expected_vocab_size}, "
                    f"got {metadata.get('vocab_size')!r}"
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid tokenizer sidecar format in {tokenizer_dir}: {exc}") from exc

        enc = tiktoken.Encoding(
            name="rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        tokenizer = cls(
            enc,
            normalization=normalization,
            pretokenizer=pretokenizer,
            pretokenizer_contract=pretokenizer_contract,
        )
        _require_sidecar_identity_unchanged(sidecar_identity)
        tokenizer._bind_artifact_dir(
            tokenizer_dir,
            semantic_fingerprint="sha256:" + semantic_digest,
            sidecar_identity=sidecar_identity,
        )
        return tokenizer

    def _bind_artifact_dir(
        self,
        tokenizer_dir,
        *,
        semantic_fingerprint=None,
        sidecar_identity=None,
    ):
        """Bind this runtime once to the artifacts it was loaded from."""
        resolved = os.path.realpath(os.fspath(tokenizer_dir))
        if self.__artifact_dir is not None and self.__artifact_dir != resolved:
            raise RuntimeError(
                "tokenizer artifact directory is already bound: "
                f"existing={self.__artifact_dir}, requested={resolved}"
            )
        if semantic_fingerprint is not None:
            if (
                not isinstance(semantic_fingerprint, str)
                or not semantic_fingerprint.startswith("sha256:")
                or len(semantic_fingerprint) != len("sha256:") + 64
            ):
                raise ValueError("tokenizer semantic_fingerprint must be a prefixed SHA-256")
            if (
                self.__semantic_fingerprint is not None
                and self.__semantic_fingerprint != semantic_fingerprint
            ):
                raise RuntimeError("tokenizer semantic fingerprint is already bound")
        if sidecar_identity is not None:
            if (
                not isinstance(sidecar_identity, dict)
                or sidecar_identity.get("schema") != TOKENIZER_SIDECAR_IDENTITY_SCHEMA
            ):
                raise ValueError("tokenizer sidecar_identity is invalid")
            if self.__sidecar_identity is not None and self.__sidecar_identity != sidecar_identity:
                raise RuntimeError("tokenizer sidecar identity is already bound")
        self.__artifact_dir = resolved
        if semantic_fingerprint is not None:
            self.__semantic_fingerprint = semantic_fingerprint
        if sidecar_identity is not None:
            self.__sidecar_identity = copy.deepcopy(sidecar_identity)

    def _bind_token_bytes_identity(self, token_bytes_identity):
        if self.__sidecar_identity is None:
            raise RuntimeError("tokenizer JSON sidecar identity is not bound")
        if not isinstance(token_bytes_identity, dict):
            raise TypeError("token_bytes_identity must be an object")
        updated = copy.deepcopy(self.__sidecar_identity)
        existing = updated["files"].get(TOKEN_BYTES_FILE)
        if existing is not None and existing != token_bytes_identity:
            raise RuntimeError("token_bytes sidecar identity differs from the bound bundle")
        updated["files"][TOKEN_BYTES_FILE] = copy.deepcopy(token_bytes_identity)
        self.__sidecar_identity = updated

    @property
    def artifact_dir(self):
        """Immutable artifact directory, or None for a newly trained in-memory tokenizer."""
        return self.__artifact_dir

    @property
    def semantic_fingerprint(self):
        """Authenticated semantic tokenizer identity, or None for in-memory training."""
        return self.__semantic_fingerprint

    @property
    def sidecar_identity(self):
        """Return a defensive copy of the authenticated bundle file identities."""
        if self.__sidecar_identity is None:
            return None
        return copy.deepcopy(self.__sidecar_identity)

    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_last_training_stats(self):
        if self._native_training_stats is None:
            return None
        return dict(self._native_training_stats)

    def get_structural_special_tokens(self):
        available = self.enc.special_tokens_set
        return frozenset(token for token in TOKENIZER_SPECIAL_TOKENS if token in available)

    def get_atomic_control_tokens(self):
        """Return all Qwen3 protocol strings that must encode as one token."""
        return frozenset(self._atomic_added_tokens)

    def get_added_token_groups(self):
        """Return Qwen3 protocol groups without exposing mutable module state."""
        return {group: tuple(tokens) for group, tokens in TOKENIZER_ADDED_TOKEN_GROUPS.items()}

    def get_added_tokens(self):
        return tuple(self._atomic_added_tokens)

    def get_added_token_descriptors(self):
        """Return Hugging Face-compatible added-token classification metadata.

        tiktoken stores every atomic token in one internal special-token table.
        This public contract preserves the Qwen3 distinction: structural ChatML
        tokens are special, while tool/FIM/think markers are ordinary added
        tokens. The default encode path recognizes every descriptor atomically,
        matching Qwen3; payload renderers use the explicit ordinary-text path.
        """
        structural = set(TOKENIZER_SPECIAL_TOKENS)
        return tuple(
            {
                "id": self.encode_special(token),
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": token in structural,
                "qwen3_role": TOKENIZER_ADDED_TOKEN_ROLES[token],
            }
            for token in self._atomic_added_tokens
        )

    def get_control_token_ids(self):
        """Return every protocol/control id that sampling penalties must ignore."""
        return frozenset(self.encode_special(token) for token in self._atomic_added_tokens)

    def encode_special(self, text):
        if text not in self._atomic_added_tokens:
            raise ValueError(f"Unknown tokenizer control token: {text!r}")
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.bos_token_id

    def get_endoftext_token_id(self):
        return self.encode_special("<|endoftext|>")

    def get_pad_token_id(self):
        return self.get_endoftext_token_id()

    def get_eos_token_id(self):
        return self.encode_special("<|im_end|>")

    def get_stop_token_ids(self):
        return frozenset({self.get_eos_token_id(), self.get_endoftext_token_id()})

    def normalize_text(self, text):
        return normalize_tokenizer_text(text)

    def _encode_non_control_text(self, text):
        """Encode untrusted payload text without activating added tokens."""
        if not text:
            return []
        return self._encode_ordinary_text(text)

    def _encode_ordinary_text(self, text):
        if self._jieba_segmenter is None:
            return self.enc.encode_ordinary(text)
        return self._jieba_segmenter.encode_ordinary(self.enc, text_pretokenize(text))

    def _normalize_allowed_special(self, allowed_special):
        if allowed_special is None:
            return frozenset()
        if allowed_special == "all":
            return frozenset(self._atomic_added_tokens)
        if isinstance(allowed_special, str):
            raise ValueError(
                "allowed_special must be a collection of exact token strings, 'all', or None"
            )
        try:
            allowed = frozenset(allowed_special)
        except TypeError as exc:
            raise ValueError("allowed_special must be an iterable of token strings") from exc
        unknown = allowed.difference(self._atomic_added_tokens)
        if unknown:
            raise ValueError(f"Unknown allowed_special tokens: {sorted(unknown)!r}")
        return allowed

    def _boundary_token_id(self, value, *, name):
        if isinstance(value, bool):
            raise ValueError(f"{name} token id must be an integer or an added-token string")
        if isinstance(value, int):
            if value < 0 or value >= self.get_vocab_size():
                raise ValueError(f"{name} token id is outside the vocabulary: {value}")
            return value
        if isinstance(value, str):
            return self.encode_special(value)
        raise ValueError(f"{name} must be an integer or an added-token string")

    def _encode_text(self, text, allowed_special):
        if self._jieba_segmenter is None:
            if not allowed_special:
                return self.enc.encode_ordinary(text)
            return self.enc.encode(
                text,
                allowed_special=set(allowed_special),
                disallowed_special=(),
            )
        if not allowed_special:
            return self._encode_ordinary_text(text)

        # Extract only explicitly allowed AddedTokens. Ordinary fragments are
        # then encoded under the exact same regex-to-Jieba boundaries as training.
        candidates = tuple(sorted(allowed_special, key=lambda token: (-len(token), token)))
        ids = []
        cursor = 0
        while cursor < len(text):
            matches = []
            for token in candidates:
                index = text.find(token, cursor)
                if index >= 0:
                    matches.append((index, -len(token), token))
            if not matches:
                ids.extend(self._encode_ordinary_text(text[cursor:]))
                break
            index, _negative_length, token = min(matches)
            if cursor < index:
                ids.extend(self._encode_ordinary_text(text[cursor:index]))
            ids.append(self.encode_special(token))
            cursor = index + len(token)
        return ids

    def encode(
        self,
        text,
        prepend=None,
        append=None,
        num_threads=8,
        *,
        allowed_special: str | Collection[str] | None = "all",
    ):
        """Encode NFC text with Qwen3-compatible AddedToken recognition.

        Qwen3 AddedToken rows are extracted atomically before ordinary BPE.
        Callers encoding untrusted payload text can pass ``allowed_special=None``
        or use the internal ordinary-text path used by the chat renderer.
        """
        allowed_special = self._normalize_allowed_special(allowed_special)
        prepend_id = None
        append_id = None
        if prepend is not None:
            prepend_id = self._boundary_token_id(prepend, name="prepend")
        if append is not None:
            append_id = self._boundary_token_id(append, name="append")

        if isinstance(text, str):
            text = self.normalize_text(text)
            ids = self._encode_text(text, allowed_special)
            if prepend is not None:
                assert prepend_id is not None
                ids = [prepend_id, *ids]
            if append is not None:
                assert append_id is not None
                ids.append(append_id)
        elif isinstance(text, list):
            text = [self.normalize_text(row) for row in text]
            if (
                isinstance(num_threads, bool)
                or not isinstance(num_threads, int)
                or num_threads <= 0
            ):
                raise ValueError(f"num_threads must be a positive integer, got {num_threads!r}")
            if self._jieba_segmenter is not None:
                ids = [self._encode_text(row, allowed_special) for row in text]
            elif allowed_special:
                ids = (
                    self.enc.encode_batch(
                        text,
                        num_threads=min(num_threads, max(1, len(text))),
                        allowed_special=set(allowed_special),
                        disallowed_special=(),
                    )
                    if text
                    else []
                )
            else:
                ids = (
                    self.enc.encode_ordinary_batch(
                        text,
                        num_threads=min(num_threads, max(1, len(text))),
                    )
                    if text
                    else []
                )
            if prepend is not None:
                assert prepend_id is not None
                ids = [[prepend_id, *ids_row] for ids_row in ids]
            if append is not None:
                assert append_id is not None
                for ids_row in ids:
                    ids_row.append(append_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

        return ids

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def encode_ordinary(
        self,
        text,
        prepend=None,
        append=None,
        num_threads=8,
    ):
        """Encode payload text while treating added-token spellings as text."""
        return self.encode(
            text,
            prepend=prepend,
            append=append,
            num_threads=num_threads,
            allowed_special=None,
        )

    def decode(self, ids, skip_special_tokens=False):
        if skip_special_tokens:
            skipped = {self.encode_special(token) for token in self.get_structural_special_tokens()}
            ids = [token_id for token_id in ids if token_id not in skipped]
        return self.enc.decode(ids)

    def decode_single_token_bytes(self, token_id):
        return self.enc.decode_single_token_bytes(token_id)

    def core_metadata(self):
        metadata = {
            "schema": TOKENIZER_METADATA_SCHEMA,
            "vocab_source": "local_training",
            "official_vocab_imported": False,
            "training_backend": TOKENIZER_TRAINING_BACKEND,
            "runtime_backend": TOKENIZER_RUNTIME_BACKEND,
            "merge_ranks_frozen": True,
            "runtime_frequency_updates": False,
            "vocab_size": self.get_vocab_size(),
            "split_pattern": self.enc._pat_str,
            "pretokenizer": self.pretokenizer,
            "pretokenizer_contract": copy.deepcopy(self.pretokenizer_contract),
            "normalization": self.normalization,
            "added_tokens": list(self.get_added_tokens()),
            "special_tokens": list(TOKENIZER_SPECIAL_TOKENS),
            "ordinary_added_tokens": list(TOKENIZER_ORDINARY_ADDED_TOKENS),
            "added_token_groups": {
                group: list(tokens) for group, tokens in self.get_added_token_groups().items()
            },
            "added_token_descriptors": list(self.get_added_token_descriptors()),
            "add_bos_token": False,
            "bos_token": None,
            "model_bos_token": "<|endoftext|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "chat_template": "chatml",
            "unicode_version": unicodedata.unidata_version,
            "roundtrip_contract": f"decode_encode_returns_{self.normalization}_text",
            "token_bytes_file": TOKEN_BYTES_FILE,
            "token_bytes_format": TOKEN_BYTES_FORMAT,
        }
        return metadata

    def save_sidecars(self, tokenizer_dir):
        """Write human-auditable tokenizer vocabulary sidecars."""
        os.makedirs(tokenizer_dir, exist_ok=True)
        special_tokens = getattr(self.enc, "_special_tokens", None)
        mergeable_ranks_raw = getattr(self.enc, "_mergeable_ranks", None)
        if not isinstance(special_tokens, dict) or not isinstance(mergeable_ranks_raw, dict):
            raise RuntimeError(
                "tiktoken Encoding internals changed; cannot write tokenizer sidecars. "
                "Expected _special_tokens and _mergeable_ranks dictionaries."
            )

        special_tokens_path = os.path.join(tokenizer_dir, "special_tokens.json")
        with open(special_tokens_path, "w", encoding="utf-8") as f:
            json.dump(special_tokens, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")

        mergeable_ranks = [
            {"token_hex": token.hex(), "rank": rank}
            for token, rank in sorted(mergeable_ranks_raw.items(), key=lambda item: item[1])
        ]
        mergeable_ranks_path = os.path.join(tokenizer_dir, "mergeable_ranks.json")
        with open(mergeable_ranks_path, "w", encoding="utf-8") as f:
            json.dump(mergeable_ranks, f, ensure_ascii=False, indent=2)
            f.write("\n")


# -----------------------------------------------------------------------------
# nanochat-specific convenience functions


def _is_tokenizer_artifact_dir(path):
    path = os.path.realpath(os.fspath(path))
    return all(
        os.path.isfile(os.path.join(path, filename))
        for filename in (
            "mergeable_ranks.json",
            "special_tokens.json",
            "tokenizer_meta.json",
            TOKEN_BYTES_FILE,
        )
    )


def _resolve_tokenizer_artifact_path(path):
    """Interpret ``path`` as a tokenizer artifact or a base directory."""
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    if _is_tokenizer_artifact_dir(path):
        return os.path.realpath(path)
    default_artifact = os.path.join(path, TOKENIZER_DEFAULT_SLOT)
    if _is_tokenizer_artifact_dir(default_artifact):
        return os.path.realpath(default_artifact)
    return None


def resolve_tokenizer_dir(base_dir=None):
    """Resolve the tokenizer artifact directory from an artifact path or base directory."""
    from nanochat.paths import get_base_dir

    base_dir = get_base_dir() if base_dir is None else base_dir
    tokenizer_dir = _resolve_tokenizer_artifact_path(base_dir)
    if tokenizer_dir is None:
        raise FileNotFoundError(
            f"Tokenizer artifact not found at {base_dir!r} or {os.path.join(base_dir, TOKENIZER_DEFAULT_SLOT)!r}; "
            "Run `python -m scripts.tok_train` first."
        )
    return tokenizer_dir


def write_token_bytes_file(path, token_bytes):
    """Write a non-executable little-endian int32 token-length sidecar."""
    if not isinstance(token_bytes, (list, tuple)):
        raise TypeError(
            f"token_bytes must be a list or tuple of integers, got {type(token_bytes).__name__}"
        )
    if any(isinstance(value, bool) or not isinstance(value, int) for value in token_bytes):
        raise TypeError("token_bytes must contain only integers")
    try:
        payload = struct.pack(f"<{len(token_bytes)}i", *token_bytes)
    except struct.error as exc:
        raise ValueError("token_bytes values must fit signed little-endian int32") from exc
    with open(path, "wb") as handle:
        handle.write(payload)


def _parse_token_bytes_payload(payload):
    if not isinstance(payload, bytes):
        raise TypeError("token_bytes payload must be bytes")
    if len(payload) % 4 != 0:
        raise ValueError(
            f"Invalid {TOKEN_BYTES_FILE}: byte length {len(payload)} is not divisible by 4"
        )
    return [value[0] for value in struct.iter_unpack("<i", payload)]


def read_token_bytes_file(path):
    """Load one stable fixed-width sidecar without executable deserialization."""
    payload, _identity = stable_file_snapshot(path)
    return _parse_token_bytes_payload(payload)


def validate_token_bytes(tokenizer, token_bytes):
    if not isinstance(token_bytes, (list, tuple)):
        raise TypeError(
            f"token_bytes must be a list or tuple of integers, got {type(token_bytes).__name__}"
        )
    if any(isinstance(value, bool) or not isinstance(value, int) for value in token_bytes):
        raise TypeError("token_bytes must contain only integers")
    expected = tokenizer.get_vocab_size()
    actual = len(token_bytes)
    if actual != expected:
        raise RuntimeError(
            f"token_bytes length does not match tokenizer vocab size: {actual} != {expected}"
        )
    if any(value < 0 for value in token_bytes):
        raise RuntimeError("token_bytes must not contain negative values")
    structural_ids = {
        tokenizer.encode_special(special): special
        for special in tokenizer.get_structural_special_tokens()
    }
    expected_values = [
        (0 if token_id in structural_ids else len(tokenizer.decode_single_token_bytes(token_id)))
        for token_id in range(expected)
    ]
    mismatch = next(
        (
            token_id
            for token_id, (actual_value, expected_value) in enumerate(
                zip(token_bytes, expected_values, strict=True)
            )
            if actual_value != expected_value
        ),
        None,
    )
    if mismatch is not None:
        token_id = mismatch
        expected_bytes = expected_values[token_id]
        actual_bytes = token_bytes[token_id]
        token_label = (
            f"structural special token {structural_ids[token_id]!r}"
            if token_id in structural_ids
            else f"ordinary token id {token_id}"
        )
        raise RuntimeError(
            f"token_bytes for {token_label} must be {expected_bytes}, got {actual_bytes}"
        )


def load_tokenizer_from_dir(tokenizer_dir):
    """Load and validate one tokenizer artifact directory as a single bundle."""
    tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
    token_bytes = get_token_bytes_for_tokenizer(tokenizer)
    return tokenizer, token_bytes


def get_token_bytes_for_tokenizer(tokenizer):
    """Load validated token byte lengths without importing the model runtime."""
    tokenizer_dir = getattr(tokenizer, "artifact_dir", None)
    if not isinstance(tokenizer_dir, str) or not tokenizer_dir:
        raise RuntimeError(
            "tokenizer is not bound to an artifact directory; load it "
            "with load_tokenizer_from_dir() or load_tokenizer_bundle()"
        )
    token_bytes_path = os.path.join(tokenizer_dir, TOKEN_BYTES_FILE)
    if not os.path.exists(token_bytes_path):
        raise FileNotFoundError(
            f"Token bytes not found at {token_bytes_path}. Run `python -m scripts.tok_train` first."
        )
    token_bytes_payload, token_bytes_identity = stable_file_snapshot(token_bytes_path)
    token_bytes = _parse_token_bytes_payload(token_bytes_payload)
    validate_token_bytes(tokenizer, token_bytes)
    sidecar_identity = getattr(tokenizer, "sidecar_identity", None)
    if sidecar_identity is not None:
        _require_sidecar_identity_unchanged(sidecar_identity)
    require_unchanged_file_snapshot(token_bytes_path, token_bytes_identity)
    bind_token_bytes_identity = getattr(tokenizer, "_bind_token_bytes_identity", None)
    if callable(bind_token_bytes_identity):
        bind_token_bytes_identity(token_bytes_identity)
    return token_bytes


def load_tokenizer_bundle():
    """Resolve the tokenizer directory and return tokenizer, bytes, and directory."""
    tokenizer_dir = resolve_tokenizer_dir()
    tokenizer, token_bytes = load_tokenizer_from_dir(tokenizer_dir)
    return tokenizer, token_bytes, tokenizer_dir
