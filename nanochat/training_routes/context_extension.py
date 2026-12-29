"""Explicit CPT context migration. Never alter the source checkpoint."""

from array import array
from dataclasses import replace

from nanochat.context_policy import resolve_context_policy
from nanochat.model_config import validate_model_config
from .rotary import rotary_limits


class CorpusWindows:
    """Split each order independently at training time. Never join different rows."""

    def __init__(self, args, limit, *, encode_document=None):
        self.limit = limit
        self.encode_document = encode_document
        self.rules = {}
        self.stats = {}
        self.documents = {} if hasattr(args, "min_train_coverage") else None
        self.fim = args.fim_rate
        allowed = {"train", "validation", *(name for name, _ in args.task)}
        if args.replay:
            allowed.add("replay")
        if args.replay_validation:
            allowed.add("replay_validation")
        for split, length, overlap in args.corpus_context:
            if split not in allowed or split in self.rules:
                raise ValueError(f"Unknown or repeated context split: {split}")
            self.rules[split] = self.check(int(length), int(overlap), limit)

    def check(self, length, overlap, cap):
        if type(length) is not int or type(overlap) is not int or not 0 <= overlap < length <= cap:
            raise ValueError(f"Require 0 <= overlap_tokens < context_tokens <= {cap}")
        if self.fim and (overlap or length != self.limit):
            raise ValueError("FIM requires full, non-overlapping windows. Use a separate CPT stage")
        return length, overlap

    def encode(self, row, split, tokenizer, overlap_check, validation):
        from .encoding import encode_row

        cap, default_overlap = self.rules.get(split, (self.limit, 0))
        size, overlap = self.check(
            row.get("context_tokens", cap), row.get("overlap_tokens", default_overlap), cap
        )
        stats = self.stats.setdefault(split, {}).setdefault(
            f"{size}/{overlap}", {"rows": 0, "chunks": 0, "targets": 0, "full_chunks": 0}
        )
        stats["rows"] += 1
        chunks = 0
        for example in encode_row(
            row, "cpt", tokenizer, size, overlap=overlap_check, validation=validation, stride_overlap=overlap,
            encode_document=self.encode_document,
        ):
            labels = example[0][1]
            stats["chunks"] += 1
            chunks += 1
            stats["targets"] += len(labels) - labels.count(-100)
            stats["full_chunks"] += int(len(labels) == size)
            yield example
        if self.documents is not None and not validation:
            # Counts span all context buckets in the original file order.
            ends = self.documents.setdefault(split, array("Q"))
            ends.append((ends[-1] if ends else 0) + chunks)


def extension_config(source, length, method):
    if length <= source.sequence_len:
        raise ValueError("Extended context must exceed the source sequence length")
    if method not in ("auto", "native"):
        raise ValueError("Context extension supports native RoPE only")
    window = None if source.long_window is None else max(source.long_window, length)
    position = source.position
    if position is not None and length > position.limits(source.sequence_len)[1]:
        position = replace(position, max_position_embeddings=length,
                           initial_max_position=position.initial_max_position if position.dynamic_cache else length)
    result = replace(source, sequence_len=length, long_window=window,
                     position=position)
    validate_model_config(result)
    return result


def apply_extension(model, config):
    model.config = config
    model.window_sizes = model._compute_window_sizes(config)
    model.rotary_seq_len, _ = rotary_limits(config)
    model.init_rotary_embeddings()
    model.context_policy = resolve_context_policy(config)


def check_extension_data(datasets, validation, old_length, target):
    # Only the primary train source can satisfy the promotion counter. Replay
    # and auxiliary tasks can be useful, but cannot stand in for it.
    primary = datasets.get("train")
    if not primary or not any(len(example[0][0]) == target for example in primary):
        raise ValueError(
            f"Context extension from {old_length} needs a primary training sample covering {target} tokens"
        )
    if not any(len(example[0][0]) == target for example in validation):
        raise ValueError(
            f"Context extension from {old_length} needs a validation sample covering {target} tokens"
        )
