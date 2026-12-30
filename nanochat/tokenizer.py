"""提供字节 BPE、Unicode 字符和 tiktoken 分词实现。

这里负责文本与 token ID 的双向转换，以及分词器文件的读取和校验。
"""

import base64
import codecs
import hashlib
import json
import os
import pickle
import re
import stat
import threading
from collections import Counter
from contextlib import contextmanager
from functools import cached_property, lru_cache
from importlib.metadata import version
from io import BytesIO
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import regex

from nanochat import chat_protocol

SPECIAL_TOKEN_REGISTRY_VERSION = 1
SPECIAL_TOKEN_IDS_V1 = {
    "<|bos|>": 256,
    "<|user_start|>": 257,
    "<|user_end|>": 258,
    "<|assistant_start|>": 259,
    "<|assistant_end|>": 260,
    "<|python_start|>": 261,
    "<|python_end|>": 262,
    "<|output_start|>": 263,
    "<|output_end|>": 264,
}
SPECIAL_TOKENS = list(SPECIAL_TOKEN_IDS_V1)
ISN_TOKENS = ("<|understand|>", "<|execute|>")


def tokenizer_sha256(tokenizer):
    return hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest()


def _registry_ids(registry_version, merge_count):
    ids = dict(SPECIAL_TOKEN_IDS_V1)
    if registry_version == 2:
        first = merge_count + len(ids)
        ids.update({name: first + index for index, name in enumerate(ISN_TOKENS)})
    return ids

_BYTE_VOCAB_SIZE = 256
_BOS_TOKEN = "<|bos|>"
_FIXED_ENCODING_PREFIX = "nanochat-rustbpe-v"
_FIXED_ENCODING_NAME = f"{_FIXED_ENCODING_PREFIX}{SPECIAL_TOKEN_REGISTRY_VERSION}"
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError("Tokenizer input must be a string")
    if not text.isascii() and _SURROGATE.search(text):
        raise ValueError("Tokenizer input contains a Unicode surrogate")


SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# -----------------------------------------------------------------------------
# Tokenizer based on rustbpe + tiktoken combo
import rustbpe
import tiktoken
from nanochat.offline import TOKENIZER_BYTES_FILENAME as TOKENIZER_BYTES_FILENAME
from nanochat.offline import TOKENIZER_SNAPSHOT_FILENAME, offline_enabled

_TIKTOKEN_OFFLINE_LOCK = threading.Lock()

SNAPSHOT_FORMAT_VERSION = 2
ENCODING_BEHAVIOR_VERSION = 2
TOKENIZER_MANIFEST_FILENAME = "training_manifest.json"
MAX_TOKENIZER_SNAPSHOT_BYTES = 16 * 1024**2
MAX_TOKENIZER_VOCAB_SIZE = 262_144
MAX_TOKEN_BYTES = 4096
MAX_SPECIAL_TOKENS = 1024
MAX_SPECIAL_NAME_BYTES = 256
MAX_PATTERN_BYTES = 4096
_MAX_MANIFEST_BYTES = 4 * 1024**2
_TIKTOKEN_VERSION = "0.11.0"  # Tested encoder version pinned in uv.lock.
JIEBA_PRETOKENIZER = "jieba-0.42.1-default-no-hmm"
JIEBA_PRETOKENIZER_V2 = "jieba-0.42.1-default-no-hmm-script-v2"
JIEBA_DEFAULT_DICTIONARY_SHA256 = "7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8"
REGEX_PRETOKENIZER_VERSION = "2025.9.1"
CHARACTER_PRETOKENIZER = "unicode-character-v1"
CHARACTER_PATTERN = r"(?s:.)"
TOKENIZER_MODES = ("bpe", "jieba", "character")
_PRETOKENIZERS = {"bpe": None, "jieba": JIEBA_PRETOKENIZER_V2, "character": CHARACTER_PRETOKENIZER}
_JIEBA_V2_PIECES = regex.compile(
    r"\p{Han}+|[\p{L}\p{M}--\p{Han}]+|\p{N}+|\p{P}+|\p{S}+"
    r"|\r\n|\r|\n|[^\S\r\n]+|(?s:.)", regex.V1,
)


def native_split_pattern(pretokenizer):
    """The split pattern allowed for a native tokenizer mode."""
    return CHARACTER_PATTERN if pretokenizer == CHARACTER_PRETOKENIZER else SPLIT_PATTERN


def native_tokenizer_mode(pretokenizer):
    if pretokenizer in (JIEBA_PRETOKENIZER, JIEBA_PRETOKENIZER_V2):
        return "jieba"
    return "character" if pretokenizer == CHARACTER_PRETOKENIZER else "bpe"


def tokenizer_behavior(mode):
    """Identify the versioned rules used for new tokenizer training."""
    if mode not in TOKENIZER_MODES:
        raise ValueError(f"Invalid tokenizer mode {mode!r}")
    pretokenizer = _PRETOKENIZERS[mode]
    pattern = native_split_pattern(pretokenizer)
    return {
        "mode": mode, "encoding_behavior_version": ENCODING_BEHAVIOR_VERSION,
        "pretokenizer": pretokenizer, "split_pattern_sha256": hashlib.sha256(pattern.encode("utf-8")).hexdigest(),
        **({"dictionary_sha256": JIEBA_DEFAULT_DICTIONARY_SHA256, "regex_version": REGEX_PRETOKENIZER_VERSION}
           if mode == "jieba" else {}),
    }


@lru_cache(maxsize=1)
def _jieba_tokenizer():
    from importlib.metadata import PackageNotFoundError

    try:
        installed = version("jieba")
    except PackageNotFoundError:
        installed = None
    if installed != "0.42.1":
        raise ValueError(f"Jieba pretokenization requires jieba==0.42.1; found {installed or 'not installed'}. "
                         "Install the project dependencies before training or loading this tokenizer.")
    import jieba
    from importlib.resources import files

    dictionary = files("jieba").joinpath("dict.txt").read_bytes()
    if hashlib.sha256(dictionary).hexdigest() != JIEBA_DEFAULT_DICTIONARY_SHA256:
        raise ValueError("Jieba default dictionary differs from the tokenizer's pinned dictionary")

    segmenter = jieba.Tokenizer()
    # Build the frequency table from the verified bytes.
    segmenter.FREQ, segmenter.total = segmenter.gen_pfdict(BytesIO(dictionary))
    segmenter.initialized = True
    return segmenter


def _jieba_v2_pieces(text, segmenter):
    """Keep Jieba word boundaries, then isolate scripts and punctuation losslessly."""
    for word in segmenter.cut(text, HMM=False):
        yield from _JIEBA_V2_PIECES.findall(word)


def _check_jieba_v2_runtime():
    from importlib.metadata import PackageNotFoundError

    try:
        installed = version("regex")
    except PackageNotFoundError:
        installed = "not installed"
    if installed != REGEX_PRETOKENIZER_VERSION:
        raise ValueError(f"Jieba v2 tokenizer requires regex=={REGEX_PRETOKENIZER_VERSION}; found {installed}.")


class UnapprovedTokenizerPattern(ValueError):
    """A nonstandard pattern needs an independently verified snapshot binding."""


def _validate_encoding_runtime():
    installed = version("tiktoken")
    if installed != _TIKTOKEN_VERSION:
        raise ValueError(f"Nanochat tokenizer snapshots require tiktoken {_TIKTOKEN_VERSION}; found {installed}.")


def _read_bounded(path, limit):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Tokenizer path must be a regular file: {path}")
        if info.st_size > limit:
            raise ValueError(f"Tokenizer file exceeds {limit} bytes: {path}")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Tokenizer file exceeds {limit} bytes: {path}")
    return data


def read_tokenizer_snapshot(path):
    """Read at most one byte past the tokenizer snapshot size limit."""
    return _read_bounded(path, MAX_TOKENIZER_SNAPSHOT_BYTES)


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key in tokenizer file: {key!r}")
        result[key] = value
    return result


def _read_json_object(data, description):
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_json_object)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError(f"Invalid {description} JSON.") from error
    if not isinstance(value, dict):
        raise ValueError(f"Invalid {description} object.")
    return value


def read_tokenizer_manifest(directory):
    path = Path(directory) / TOKENIZER_MANIFEST_FILENAME
    return _read_json_object(_read_bounded(path, _MAX_MANIFEST_BYTES), "tokenizer training manifest")


def _check_sha256(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA-256 tokenizer fingerprint.")


def _validate_version_metadata(versions):
    if not isinstance(versions, dict) or any(not isinstance(value, str) for value in versions.values()):
        raise ValueError("Invalid tokenizer version metadata.")
    return versions


def _bounded_text(value, limit, name):
    if not isinstance(value, str) or not value or len(value) > limit:
        raise ValueError(f"Invalid tokenizer snapshot {name}.")
    try:
        if len(value.encode("utf-8")) > limit:
            raise ValueError(f"Tokenizer snapshot {name} exceeds {limit} UTF-8 bytes.")
    except UnicodeError as error:
        raise ValueError(f"Invalid Unicode in tokenizer snapshot {name}.") from error


@contextmanager
def _offline_tiktoken_loading():
    if not offline_enabled():
        yield
        return
    import tiktoken.load as tiktoken_load

    def reject_cache_miss(blobpath):
        raise FileNotFoundError(
            f"tiktoken missing cached resource {blobpath}; NANOCHAT_OFFLINE=1 forbids downloading it"
        )

    with _TIKTOKEN_OFFLINE_LOCK:
        original = tiktoken_load.read_file
        try:
            tiktoken_load.read_file = reject_cache_miss
            yield
        finally:
            tiktoken_load.read_file = original


def _validate_vocab(mergeable_ranks, special_tokens, registry_version=1):
    if b"" in mergeable_ranks or any(bytes([byte]) not in mergeable_ranks for byte in range(_BYTE_VOCAB_SIZE)):
        raise ValueError("Tokenizer must cover all single bytes and contain no empty token.")
    token_ids = [*mergeable_ranks.values(), *special_tokens.values()]
    if any(type(token_id) is not int for token_id in token_ids) or sorted(token_ids) != list(range(len(token_ids))):
        raise ValueError("Tokenizer must have unique, contiguous token IDs.")
    if special_tokens != _registry_ids(registry_version, len(mergeable_ranks)):
        raise ValueError(f"Tokenizer special IDs do not match registry v{registry_version}.")
    if any(mergeable_ranks[bytes([byte])] != byte for byte in range(_BYTE_VOCAB_SIZE)):
        raise ValueError("Tokenizer registry v1 requires each base byte ID to equal its byte value.")


def _encode_snapshot(pattern, mergeable_ranks, special_tokens, bos_token, registry_version=1, pretokenizer=None):
    snapshot = {
        "format_version": SNAPSHOT_FORMAT_VERSION,
        "encoding_behavior_version": ENCODING_BEHAVIOR_VERSION,
        "pattern": pattern,
        "mergeable_ranks": [
            [base64.b64encode(token).decode("ascii"), rank]
            for token, rank in sorted(mergeable_ranks.items(), key=lambda item: item[1])
        ],
        "special_tokens": sorted(special_tokens.items()),
        "bos_token": bos_token,
        "special_token_registry_version": registry_version,
        "bos_token_id": special_tokens[bos_token],
    }
    if pretokenizer is not None:
        snapshot["pretokenizer"] = pretokenizer
    return json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


class RustBPETokenizer:
    """Build native vocabularies and encode them with tiktoken."""

    def __init__(self, enc, bos_token, *, versions=None, pretokenizer=None):
        self.registry_version = {f"{_FIXED_ENCODING_PREFIX}{i}": i for i in (1, 2)}.get(enc.name)
        self._fixed_special_ids = self.registry_version is not None
        if self._fixed_special_ids:
            _validate_encoding_runtime()
            _validate_vocab(enc._mergeable_ranks, enc._special_tokens, self.registry_version)
            if bos_token != _BOS_TOKEN:
                raise ValueError(f"Tokenizer registry v1 requires {_BOS_TOKEN!r} as BOS.")
        elif enc.name.startswith(_FIXED_ENCODING_PREFIX):
            raise ValueError(f"Unsupported tokenizer registry encoding: {enc.name!r}.")
        self.enc = enc
        self.pretokenizer = pretokenizer
        if pretokenizer == JIEBA_PRETOKENIZER_V2:
            _check_jieba_v2_runtime()
        self._segmenter = (_jieba_tokenizer() if pretokenizer in (JIEBA_PRETOKENIZER, JIEBA_PRETOKENIZER_V2)
                           else None)
        self._bos_token = bos_token
        self.bos_token_id = self.encode_special(bos_token)
        self._encoding_versions = {"tiktoken": version("tiktoken")} if versions is None else dict(versions)

    def __getstate__(self):
        # Jieba owns a process-local RLock. Rebuild it from the pinned default
        # dictionary in each dataloader worker instead of pickling its internals.
        return {key: value for key, value in self.__dict__.items() if key != "_segmenter"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.pretokenizer == JIEBA_PRETOKENIZER_V2:
            _check_jieba_v2_runtime()
        self._segmenter = (_jieba_tokenizer() if self.pretokenizer in (JIEBA_PRETOKENIZER, JIEBA_PRETOKENIZER_V2)
                           else None)

    def with_instruction_tokens(self):
        """Create an append-only registry-v2 branch of a native v1 tokenizer."""
        if self.registry_version != 1 or self.get_vocab_size() + 2 > MAX_TOKENIZER_VOCAB_SIZE:
            raise ValueError("ISN expansion requires an eligible registry-v1 tokenizer")
        ranks = self.enc._mergeable_ranks
        enc = tiktoken.Encoding(name=f"{_FIXED_ENCODING_PREFIX}2", pat_str=self.enc._pat_str,
                                mergeable_ranks=ranks.copy(), special_tokens=_registry_ids(2, len(ranks)))
        return type(self)(enc, _BOS_TOKEN, versions=self.get_encoding_versions(), pretokenizer=self.pretokenizer)

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size, *, mode=None, jieba=False, character=False):
        if jieba and character:
            raise ValueError("Jieba and Unicode character modes are mutually exclusive.")
        legacy_mode = "jieba" if jieba else "character" if character else None
        if mode is not None and legacy_mode is not None and mode != legacy_mode:
            raise ValueError("Tokenizer mode conflicts with the legacy mode flag.")
        mode = mode if mode is not None else legacy_mode or "bpe"
        if mode not in TOKENIZER_MODES:
            raise ValueError(f"Invalid tokenizer mode {mode!r}.")
        special_tokens = dict(SPECIAL_TOKEN_IDS_V1)
        if type(vocab_size) is not int or vocab_size > MAX_TOKENIZER_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be an integer at most {MAX_TOKENIZER_VOCAB_SIZE}.")
        vocab_size_no_special = vocab_size - len(special_tokens)
        if vocab_size_no_special < _BYTE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {_BYTE_VOCAB_SIZE + len(special_tokens)}, got {vocab_size}.")
        def validated_texts():
            for text in text_iterator:
                _validate_text(text)
                if text:
                    yield text

        texts = validated_texts()
        first = next(texts, None)
        if first is None:
            raise ValueError("Tokenizer training requires nonempty text.")
        texts = chain((first,), texts)
        if mode == "character":
            return cls._train_characters(texts, vocab_size_no_special - _BYTE_VOCAB_SIZE)
        tokenizer = rustbpe.Tokenizer()
        pretokenizer = _PRETOKENIZERS[mode]
        if mode == "jieba":
            _check_jieba_v2_runtime()
            segmenter = _jieba_tokenizer()
            texts = (piece for text in texts for piece in _jieba_v2_pieces(text, segmenter))
        tokenizer.train_from_iterator(texts, vocab_size_no_special, pattern=SPLIT_PATTERN)
        # Shift every learned merge by the same amount to reserve the fixed IDs and preserve merge priority.
        mergeable_ranks = {
            bytes(token): rank if rank < _BYTE_VOCAB_SIZE else rank + len(special_tokens)
            for token, rank in tokenizer.get_mergeable_ranks()
        }
        enc = tiktoken.Encoding(
            name=_FIXED_ENCODING_NAME,
            pat_str=tokenizer.get_pattern(),
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
            explicit_n_vocab=len(mergeable_ranks) + len(special_tokens),
        )
        versions = {name: version(name) for name in ("rustbpe", "tiktoken")}
        if mode == "jieba":
            versions.update(jieba=version("jieba"), regex=version("regex"))
        return cls(enc, _BOS_TOKEN, versions=versions, pretokenizer=pretokenizer)

    @classmethod
    def _train_characters(cls, texts, capacity):
        # ASCII already has stable single-byte IDs. Only non-ASCII scalars
        # compete for the remaining vocabulary slots.
        counts = Counter()
        for text in texts:
            if not text.isascii():
                counts.update(char for char in text if not char.isascii())
        learned = sorted(counts, key=lambda char: (-counts[char], char))[:capacity]
        ranks = {bytes([byte]): byte for byte in range(_BYTE_VOCAB_SIZE)}
        ranks.update((char.encode("utf-8"), rank) for rank, char in enumerate(
            learned, start=_BYTE_VOCAB_SIZE + len(SPECIAL_TOKEN_IDS_V1)))
        enc = tiktoken.Encoding(name=_FIXED_ENCODING_NAME, pat_str=CHARACTER_PATTERN,
                                mergeable_ranks=ranks, special_tokens=dict(SPECIAL_TOKEN_IDS_V1))
        return cls(enc, _BOS_TOKEN, pretokenizer=CHARACTER_PRETOKENIZER)

    @classmethod
    def from_directory(cls, tokenizer_dir, *, expected_sha256=None):
        """Load a canonical JSON tokenizer, optionally bound to an independent SHA-256."""
        directory = Path(tokenizer_dir).expanduser().resolve()
        snapshot_path = directory / TOKENIZER_SNAPSHOT_FILENAME
        snapshot = read_tokenizer_snapshot(snapshot_path)
        digest = hashlib.sha256(snapshot).hexdigest()
        if expected_sha256 is not None:
            _check_sha256(expected_sha256)
            if expected_sha256 != digest:
                raise ValueError("Tokenizer snapshot SHA-256 does not match the expected fingerprint.")
        versions, expected_vocab_size = {}, None
        try:
            manifest = read_tokenizer_manifest(directory)
        except FileNotFoundError:
            manifest = None
        if manifest is not None:
            outputs = manifest.get("outputs")
            expected = {"sha256": digest, "size": len(snapshot)}
            if (manifest.get("tokenizer_snapshot_sha256") != digest
                    or not isinstance(outputs, dict) or outputs.get(TOKENIZER_SNAPSHOT_FILENAME) != expected):
                raise ValueError("Tokenizer snapshot does not match its training manifest.")
            versions = _validate_version_metadata(manifest.get("encoding_versions", {}))
            expected_vocab_size = manifest.get("actual_vocab_size")
            if type(expected_vocab_size) is not int or expected_vocab_size <= 0:
                raise ValueError("Tokenizer training manifest must declare its actual vocabulary size.")
        tokenizer = cls.from_snapshot_bytes(snapshot, versions=versions, expected_vocab_size=expected_vocab_size)
        tokenizer._artifact_path = snapshot_path
        if manifest is not None:
            tokenizer._check_manifest_artifacts(directory, manifest)
        return tokenizer

    def _check_manifest_artifacts(self, directory, manifest):
        policy = manifest.get("sampling_policy")
        records = manifest["outputs"]
        if "sampling_policy" in manifest or "identity_sha256" in manifest:
            if not isinstance(policy, dict):
                raise ValueError("Invalid tokenizer sampling policy.")
            identity = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":"),
                                                 ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
            if identity != manifest.get("identity_sha256"):
                raise ValueError("Tokenizer training manifest sampling identity differs.")
            behavior = policy.get("tokenizer_behavior")
            if (("tokenizer_behavior" in policy and behavior != tokenizer_behavior(native_tokenizer_mode(self.pretokenizer)))
                    or policy.get("pattern") != self.enc._pat_str
                    or policy.get("tokenizer_mode") != self.pretokenizer
                    or policy.get("special_token_registry_version") != self.registry_version
                    or type(policy.get("vocab_size")) is not int
                    or not self.get_vocab_size() <= policy["vocab_size"] <= MAX_TOKENIZER_VOCAB_SIZE):
                raise ValueError("Tokenizer training manifest does not describe the loaded snapshot.")
            self._target_vocab_size = policy["vocab_size"]
            if TOKENIZER_BYTES_FILENAME not in records:
                raise ValueError("Tokenizer training manifest is missing its token_bytes.pt record.")
        if TOKENIZER_BYTES_FILENAME in records:
            import torch

            path = directory / TOKENIZER_BYTES_FILENAME
            data = _read_bounded(path, MAX_TOKENIZER_VOCAB_SIZE * 8 + 65_536)
            if records[TOKENIZER_BYTES_FILENAME] != {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}:
                raise ValueError(f"Tokenizer byte weights do not match the training manifest: {path}")
            try:
                lengths = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
            except (EOFError, OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
                raise ValueError(f"Invalid tokenizer byte weights: {path}") from error
            if (not isinstance(lengths, torch.Tensor) or lengths.dtype != torch.int32
                    or not torch.equal(lengths, get_token_bytes(tokenizer=self))):
                raise ValueError(f"Tokenizer byte weights differ from the bound vocabulary: {path}")

    @cached_property
    def _snapshot_bytes(self) -> bytes:
        if not self._fixed_special_ids:
            raise ValueError("Tokenizer snapshots require the current special-token registry.")
        _validate_encoding_runtime()
        if any(len(token) > MAX_TOKEN_BYTES for token in self.enc._mergeable_ranks):
            raise ValueError(f"Tokenizer merge token exceeds the snapshot limit of {MAX_TOKEN_BYTES} bytes.")
        # This is the actual encoder configuration, including any stored training pattern.
        data = _encode_snapshot(
            self.enc._pat_str, self.enc._mergeable_ranks, self.enc._special_tokens, self._bos_token, self.registry_version,
            self.pretokenizer,
        )
        if len(data) > MAX_TOKENIZER_SNAPSHOT_BYTES:
            raise ValueError(f"Tokenizer snapshot exceeds {MAX_TOKENIZER_SNAPSHOT_BYTES} bytes.")
        return data

    def to_snapshot_bytes(self) -> bytes:
        """Return the canonical UTF-8 payload used for checkpoint fingerprints."""
        return self._snapshot_bytes

    @classmethod
    def from_snapshot_bytes(cls, data: bytes, *, versions=None, expected_vocab_size=None):
        """Rebuild the exact encoding declared by a canonical tokenizer snapshot."""
        if not isinstance(data, bytes):
            raise TypeError("Tokenizer snapshot must be UTF-8 bytes.")
        if len(data) > MAX_TOKENIZER_SNAPSHOT_BYTES:
            raise ValueError(f"Tokenizer snapshot exceeds {MAX_TOKENIZER_SNAPSHOT_BYTES} bytes.")
        snapshot = _read_json_object(data, "tokenizer snapshot")
        format_version = snapshot.get("format_version")
        if type(format_version) is not int or format_version != SNAPSHOT_FORMAT_VERSION:
            raise ValueError(f"Unsupported tokenizer snapshot format version: {format_version!r}.")
        behavior_version = snapshot.get("encoding_behavior_version")
        if type(behavior_version) is not int or behavior_version != ENCODING_BEHAVIOR_VERSION:
            raise ValueError(f"Unsupported tokenizer encoding behavior version: {behavior_version!r}.")
        fields = {"format_version", "encoding_behavior_version", "pattern", "bos_token",
                  "mergeable_ranks", "special_tokens", "special_token_registry_version", "bos_token_id"}
        pretokenizer = snapshot.get("pretokenizer")
        if "pretokenizer" in snapshot:
            if pretokenizer not in (JIEBA_PRETOKENIZER, JIEBA_PRETOKENIZER_V2, CHARACTER_PRETOKENIZER):
                raise ValueError("Unsupported tokenizer pretokenizer.")
            fields.add("pretokenizer")
        registry_version = snapshot.get("special_token_registry_version")
        if type(registry_version) is not int or registry_version not in (1, 2):
            raise ValueError("Unsupported tokenizer special token registry version.")
        if set(snapshot) != fields:
            raise ValueError("Invalid tokenizer snapshot fields.")

        pattern, bos_token = snapshot["pattern"], snapshot["bos_token"]
        _bounded_text(pattern, MAX_PATTERN_BYTES, "split pattern")
        if pattern != native_split_pattern(pretokenizer):
            raise UnapprovedTokenizerPattern("Unapproved tokenizer split pattern.")
        _bounded_text(bos_token, MAX_SPECIAL_NAME_BYTES, "BOS token name")
        merge_entries, special_entries = snapshot["mergeable_ranks"], snapshot["special_tokens"]
        if not isinstance(merge_entries, list) or not isinstance(special_entries, list):
            raise ValueError("Tokenizer vocabulary entries must be arrays.")
        vocab_size = len(merge_entries) + len(special_entries)
        if (len(merge_entries) < _BYTE_VOCAB_SIZE or not 1 <= len(special_entries) <= MAX_SPECIAL_TOKENS
                or vocab_size > MAX_TOKENIZER_VOCAB_SIZE):
            raise ValueError("Tokenizer vocabulary size or special token count is outside supported limits.")
        if expected_vocab_size is not None and (type(expected_vocab_size) is not int or vocab_size != expected_vocab_size):
            raise ValueError(f"Tokenizer vocabulary size {vocab_size} does not match expected size {expected_vocab_size}.")
        if len(special_entries) != len(_registry_ids(registry_version, len(merge_entries))):
            raise ValueError(f"Tokenizer special IDs do not match registry v{registry_version}.")

        ids, special_tokens = set(), {}
        for entries, special in ((special_entries, True), (merge_entries, False)):
            for entry in entries:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise ValueError("Invalid tokenizer vocabulary entry.")
                name, token_id = entry
                if type(token_id) is not int or not 0 <= token_id < vocab_size or token_id in ids:
                    raise ValueError("Tokenizer must have unique, contiguous token IDs.")
                ids.add(token_id)
                if special:
                    _bounded_text(name, MAX_SPECIAL_NAME_BYTES, "special token name")
                    if name in special_tokens:
                        raise ValueError("Duplicate tokenizer special token name.")
                    special_tokens[name] = token_id
                elif (not isinstance(name, str) or not 1 <= len(name) <= 4 * ((MAX_TOKEN_BYTES + 2) // 3)
                      or not name.isascii()):
                    raise ValueError("Invalid or oversized tokenizer Base64 entry.")
        if bos_token != _BOS_TOKEN or bos_token not in special_tokens:
            raise ValueError("Tokenizer snapshot must declare BOS as a special token.")
        if type(snapshot["bos_token_id"]) is not int or snapshot["bos_token_id"] != special_tokens[bos_token]:
            raise ValueError("Tokenizer snapshot BOS ID does not match the special token mapping.")
        mergeable_ranks = {}
        for encoded_token, rank in merge_entries:
            try:
                token = base64.b64decode(encoded_token, validate=True)
            except ValueError as error:
                raise ValueError("Invalid tokenizer Base64 entry.") from error
            if not 1 <= len(token) <= MAX_TOKEN_BYTES or token in mergeable_ranks:
                raise ValueError("Duplicate, empty or oversized tokenizer byte token.")
            if pretokenizer == CHARACTER_PRETOKENIZER and len(token) > 1:
                try:
                    scalar = token.decode("utf-8")
                except UnicodeDecodeError as error:
                    raise ValueError("Invalid UTF-8 character token.") from error
                if len(scalar) != 1:
                    raise ValueError("Each learned character token must represent one Unicode character.")
            mergeable_ranks[token] = rank
        _validate_vocab(mergeable_ranks, special_tokens, registry_version)
        canonical = _encode_snapshot(pattern, mergeable_ranks, special_tokens, bos_token, registry_version, pretokenizer)
        if canonical != data:
            raise ValueError("Tokenizer snapshot JSON is not canonical.")

        _validate_encoding_runtime()
        enc = tiktoken.Encoding(
            name=f"{_FIXED_ENCODING_PREFIX}{registry_version}",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        tokenizer = cls(enc, bos_token, versions={} if versions is None else versions, pretokenizer=pretokenizer)
        tokenizer._snapshot_bytes = canonical
        return tokenizer

    def get_encoding_versions(self) -> dict[str, str]:
        """Report package versions for checkpoint metadata."""
        return self._encoding_versions.copy()

    @classmethod
    def from_pretrained(cls, tiktoken_name):
        # https://github.com/openai/tiktoken/blob/eedc8563/tiktoken_ext/openai_public.py
        # tiktoken has no offline flag; guard its network path on a cache miss.
        with _offline_tiktoken_loading():
            enc = tiktoken.get_encoding(tiktoken_name)
        # tiktoken calls the special document delimiter token "<|endoftext|>"
        # yes this is confusing because this token is almost always PREPENDED to the beginning of the document
        # it most often is used to signal the start of a new sequence to the LLM during inference etc.
        # so in nanoChat we always use "<|bos|>" short for "beginning of sequence", but historically it is often called "<|endoftext|>".
        return cls(enc, "<|endoftext|>")

    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_special_tokens(self):
        return self.enc.special_tokens_set

    def id_to_token(self, id):
        """Display one token without replacing incomplete UTF-8 with U+FFFD."""
        raw = self.decode_single_token_bytes(id)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return "".join(f"\\x{byte:02x}" for byte in raw)

    @lru_cache(maxsize=32)
    def encode_special(self, text):
        if self._fixed_special_ids:
            return self.enc._special_tokens[text]
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.bos_token_id

    def _boundary_token_id(self, value, argument):
        if value is None:
            return None
        if isinstance(value, str) and value in self.enc._special_tokens:
            return self.enc._special_tokens[value]
        if type(value) is int and 0 <= value < self.get_vocab_size():
            if self._fixed_special_ids:
                return value
            try:
                self.enc.decode_single_token_bytes(value)
                return value
            except KeyError:
                pass  # Some pretrained tiktoken encodings have gaps in their IDs.
        raise ValueError(f"{argument} must be a valid token ID or a registered special token name.")

    def _encode_ordinary(self, text):
        if self._segmenter is None:
            return self.enc.encode_ordinary(text)
        pieces = (_jieba_v2_pieces(text, self._segmenter) if self.pretokenizer == JIEBA_PRETOKENIZER_V2
                  else self._segmenter.cut(text, HMM=False))
        return [token for piece in pieces
                for token in self.enc.encode_ordinary(piece)]

    def encode(self, text, prepend=None, append=None, num_threads=8):
        """Encode ordinary text in order. num_threads is a batch worker limit."""
        prepend_id = self._boundary_token_id(prepend, "prepend")
        append_id = self._boundary_token_id(append, "append")

        if isinstance(text, str):
            _validate_text(text)
            ids = self._encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend_id) # TODO: slightly inefficient here? :( hmm
            if append is not None:
                ids.append(append_id)
        elif isinstance(text, list):
            if type(num_threads) is not int or num_threads < 1:
                raise ValueError("num_threads must be a positive integer for batch encoding.")
            for document in text:
                _validate_text(document)
            # tiktoken creates a fresh executor for each batch. Short documents
            # cost less to encode directly than to dispatch as individual jobs.
            # Bound total serial work as well as the mean length per document.
            if (self._segmenter is not None or num_threads == 1 or len(text) <= 1
                    or sum(map(len, text)) <= min(192 * len(text), 24576)):
                ids = [self._encode_ordinary(document) for document in text]
            else:
                ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
            if prepend is not None:
                for ids_row in ids:
                    ids_row.insert(0, prepend_id) # TODO: same
            if append is not None:
                for ids_row in ids:
                    ids_row.append(append_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

        return ids

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode(self, ids):
        return self.enc.decode(ids)

    def decode_single_token_bytes(self, token_id):
        return self.enc.decode_single_token_bytes(token_id)

    def decode_stream(self, token_ids):
        """Yield text as complete UTF-8 characters arrive from token_ids."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token_id in token_ids:
            text = decoder.decode(self.decode_single_token_bytes(token_id))
            if text:
                yield text

        text = decoder.decode(b"", final=True)
        if text:
            yield text

    def save(self, tokenizer_dir):
        """Publish the same canonical bytes used by a checkpoint tokenizer binding."""
        directory = Path(tokenizer_dir)
        directory.mkdir(parents=True, exist_ok=True)
        snapshot_path = directory / TOKENIZER_SNAPSHOT_FILENAME
        snapshot = self.to_snapshot_bytes()

        def check_existing():
            if snapshot_path.is_symlink() or read_tokenizer_snapshot(snapshot_path) != snapshot:
                raise ValueError(f"Refusing to overwrite a published tokenizer: {snapshot_path}")
            self.from_directory(directory)

        if snapshot_path.exists() or snapshot_path.is_symlink():
            check_existing()
            return
        if any((directory / name).exists() or (directory / name).is_symlink()
               for name in (TOKENIZER_MANIFEST_FILENAME, TOKENIZER_BYTES_FILENAME)):
            raise ValueError(f"Refusing to publish into an incomplete tokenizer directory: {directory}")
        staged = None
        try:
            with NamedTemporaryFile(dir=directory, prefix=".tokenizer-", delete=False) as stream:
                staged = Path(stream.name)
                stream.write(snapshot)
            try:
                os.link(staged, snapshot_path)
            except FileExistsError:
                check_existing()
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        print(f"Saved tokenizer encoding to {snapshot_path}")

    def render_conversation(self, conversation, max_tokens=None, *, allow_empty_assistant=False):
        """
        Tokenize a single Chat conversation (which we call a "doc" or "document" here).
        Returns:
        - ids: list[int] is a list of token ids of this rendered conversation
        - mask: list[int] of same length, mask = 1 for tokens that the Assistant is expected to train on.
        An explicit max_tokens retains a raw prefix. Use render_complete_assistant_prefix for SFT.
        """
        return chat_protocol.render_conversation(self, conversation, max_tokens, allow_empty_assistant=allow_empty_assistant)

    def render_supervised_conversation(self, conversation, max_tokens=None, *, allow_empty_assistant=False):
        return chat_protocol.render_supervised_conversation(
            self, conversation, max_tokens, allow_empty_assistant=allow_empty_assistant,
        )

    def render_complete_supervised_prefix(self, conversation, max_tokens, assistant_end):
        return chat_protocol.render_complete_supervised_prefix(self, conversation, max_tokens, assistant_end)

    def visualize_tokenization(self, ids, mask, with_token_id=False):
        """Small helper function useful in debugging: visualize the tokenization of render_conversation"""
        RED = '\033[91m'
        GREEN = '\033[92m'
        RESET = '\033[0m'
        GRAY = '\033[90m'
        tokens = []
        for token_id, mask_val in zip(ids, mask):
            token_str = self.id_to_token(token_id)
            color = GREEN if mask_val == 1 else RED
            tokens.append(f"{color}{token_str}{RESET}")
            if with_token_id:
                tokens.append(f"{GRAY}({token_id}){RESET}")
        return '|'.join(tokens)

    def render_for_completion(self, conversation, *, max_tokens=None):
        """
        Used during Reinforcement Learning. In that setting, we want to
        render the conversation priming the Assistant for a completion.
        Unlike the Chat SFT case, we don't need to return the mask.
        """
        return chat_protocol.render_for_completion(self, conversation, max_tokens=max_tokens)

    def render_next_turn(self, user_text, *, history_tokens=None, system_text=None):
        """Prime a CLI turn with the same renderer used by training/evaluation.

        Earlier generated tokens stay byte-for-byte in history, including tool
        output and non-text special tokens that cannot be round-tripped through
        plain text decoding.
        """
        return chat_protocol.render_next_turn(self, user_text, history_tokens=history_tokens, system_text=system_text)


def render_complete_assistant_prefix(tokenizer, conversation, max_tokens, assistant_end):
    """Return a complete SFT prefix and its dropped token count, if a reply fits."""
    return chat_protocol.render_complete_assistant_prefix(tokenizer, conversation, max_tokens, assistant_end)

# -----------------------------------------------------------------------------
# nanochat-specific convenience functions

def get_tokenizer(tokenizer_dir=None, *, expected_sha256=None):
    if expected_sha256 is None:
        expected_sha256 = os.environ.get("NANOCHAT_TOKENIZER_SHA256") or None
    return RustBPETokenizer.from_directory(get_tokenizer_dir(tokenizer_dir), expected_sha256=expected_sha256)


def get_tokenizer_dir(tokenizer_dir=None):
    from nanochat.common import get_base_dir

    if tokenizer_dir == "":
        raise ValueError("An explicit tokenizer directory must be nonempty")
    selected = tokenizer_dir if tokenizer_dir is not None else os.environ.get("NANOCHAT_TOKENIZER_DIR")
    return Path(selected or Path(get_base_dir()) / "tokenizer").expanduser().resolve()


def tokenizer_artifact_info(tokenizer):
    path = getattr(tokenizer, "_artifact_path", None)
    native = tokenizer.registry_version is not None
    return {
        "tokenizer_dir": str(path.parent) if path is not None else None,
        "tokenizer_snapshot": str(path) if path is not None else None,
        "tokenizer_mode": native_tokenizer_mode(tokenizer.pretokenizer) if native else "external",
        "pretokenizer": tokenizer.pretokenizer,
        "target_vocab_size": getattr(tokenizer, "_target_vocab_size", None),
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "tokenizer_sha256": tokenizer_sha256(tokenizer) if native else None,
        "special_token_registry_version": tokenizer.registry_version,
    }

def get_token_bytes(device="cpu", *, tokenizer=None):
    """Derive BPB byte weights from the active tokenizer, including its special IDs."""
    import torch
    if tokenizer is None:
        tokenizer = get_tokenizer()
    special_ids = {tokenizer.encode_special(name) for name in tokenizer.get_special_tokens()}
    lengths = [0 if token_id in special_ids else len(tokenizer.decode_single_token_bytes(token_id))
               for token_id in range(tokenizer.get_vocab_size())]
    return torch.tensor(lengths, dtype=torch.int32, device=device)
