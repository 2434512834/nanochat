"""Jieba hard boundaries applied after the canonical Qwen3 regex stage."""

from __future__ import annotations

import io
from functools import lru_cache
from types import MappingProxyType

import jieba
import regex as unicode_regex

from nanochat.fingerprints import stable_file_snapshot

JIEBA_PRETOKENIZER = "qwen3_jieba_v1"
JIEBA_TRAINING_BOUNDARY = "\x00"
JIEBA_CONTRACT_SCHEMA = "nanochat.qwen3_jieba_contract.v1"

_HAN_PATTERN = unicode_regex.compile(r"\p{Script=Han}")


@lru_cache(maxsize=1)
def _default_jieba_dictionary_snapshot():
    """Build one immutable frequency table from authenticated package bytes."""
    tokenizer = jieba.Tokenizer()
    handle = tokenizer.get_dict_file()
    try:
        dictionary_path = getattr(handle, "name", None)
    finally:
        handle.close()
    if not isinstance(dictionary_path, str) or not dictionary_path:
        raise RuntimeError("jieba default dictionary has no stable filesystem path")
    payload, identity = stable_file_snapshot(dictionary_path)
    frequencies, total = tokenizer.gen_pfdict(io.BytesIO(payload))
    digest = identity.get("sha256")
    if not isinstance(digest, str) or not digest.startswith("sha256:"):
        raise RuntimeError("jieba default dictionary has no authenticated SHA-256")
    if not frequencies or not isinstance(total, int) or total <= 0:
        raise RuntimeError("jieba default dictionary produced an invalid frequency table")
    return MappingProxyType(frequencies), total, digest


def default_jieba_dictionary_sha256() -> str:
    """Return the hash of the exact package bytes used by segmentation."""
    return _default_jieba_dictionary_snapshot()[2]


def jieba_pretokenizer_contract(*, regex_pattern: str, training_split_pattern: str) -> dict:
    """Return the complete identity of the deterministic regex-to-Jieba pipeline."""
    return {
        "schema": JIEBA_CONTRACT_SCHEMA,
        "algorithm": JIEBA_PRETOKENIZER,
        "regex_pattern": regex_pattern,
        "han_scope": "qwen3_regex_pretokens_containing_han",
        "jieba_mode": "precise",
        "jieba_version": jieba.__version__,
        "dictionary_source": "jieba_package_default",
        "dictionary_sha256": default_jieba_dictionary_sha256(),
        "dictionary_cache": "bypass_global_jieba_cache",
        "cut_all": False,
        "hmm": False,
        "training_boundary": "U+0000",
        "training_split_pattern": training_split_pattern,
        "output_stage": "bpe_mergeable_ranks",
    }


class JiebaSegmenter:
    """Precisely split Han-containing, already-created Qwen3 regex pretokens."""

    def __init__(self):
        # Initialize directly from authenticated package bytes. Jieba 0.42.1's
        # normal initialize() path trusts a process-global /tmp/jieba.cache for
        # the default dictionary, so using it would make segmentation depend on
        # external mutable state not covered by artifact metadata.
        frequencies, total, _digest = _default_jieba_dictionary_snapshot()
        self._tokenizer = jieba.Tokenizer()
        self._tokenizer.FREQ = frequencies
        self._tokenizer.total = total
        self._tokenizer.initialized = True

    def segment_pretokens(self, pretokens) -> tuple[str, ...]:
        output: list[str] = []
        source: list[str] = []
        for pretoken in pretokens:
            if not isinstance(pretoken, str):
                raise TypeError(
                    "jieba pretokens must be strings, "
                    f"got {type(pretoken).__name__}"
                )
            source.append(pretoken)
            if _HAN_PATTERN.search(pretoken) is not None:
                output.extend(self._tokenizer.cut(pretoken, cut_all=False, HMM=False))
            else:
                output.append(pretoken)

        reconstructed = "".join(output)
        original = "".join(source)
        if reconstructed != original:
            raise RuntimeError(
                "regex-to-jieba pretokenization lost input characters: "
                f"expected {original!r}, reconstructed {reconstructed!r}"
            )
        if any(not segment for segment in output):
            raise RuntimeError("jieba segmentation produced an empty segment")
        return tuple(output)

    def training_text(self, pretokens) -> str:
        """Insert trainer-only hard boundaries between final pretokens."""
        return JIEBA_TRAINING_BOUNDARY.join(self.segment_pretokens(pretokens))

    def encode_ordinary(self, encoding, pretokens) -> list[int]:
        """Encode every final piece through ordinary BPE mergeable ranks."""
        ids: list[int] = []
        for segment in self.segment_pretokens(pretokens):
            ids.extend(encoding.encode_ordinary(segment))
        return ids
