"""Explicit CPT context migration. Never alter the source checkpoint."""

from array import array
from dataclasses import replace

from nanochat.context_policy import resolve_context_policy
from nanochat.model_config import validate_model_config
from .rotary import rotary_limits, yarn_gain


class CorpusWindows:
    """Split each order independently at training time. Never join different rows."""

    def __init__(self, args, limit):
        self.limit = limit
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
            row, "cpt", tokenizer, size, overlap=overlap_check, validation=validation, stride_overlap=overlap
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
    mode = method if method != "auto" else ("linear" if source.rope_mode == "native" else source.rope_mode)
    if source.rope_mode != "native" and mode != source.rope_mode:
        raise ValueError("Cannot change the scaling family of an already scaled checkpoint")
    factor = 1.0 if mode == "native" else source.rope_factor * length / source.sequence_len
    window = None if source.long_window is None else max(source.long_window, length)
    position = source.position
    if position is not None and length > position.limits(source.sequence_len)[1]:
        position = replace(position, max_position_embeddings=length,
                           initial_max_position=position.initial_max_position if position.dynamic_cache else length)
    result = replace(source, sequence_len=length, long_window=window, rope_mode=mode, rope_factor=factor,
                     position=position)
    validate_model_config(result)
    return result


def apply_extension(model, config):
    model.config = config
    model.window_sizes = model._compute_window_sizes(config)
    model.rotary_seq_len, _ = rotary_limits(config)
    for block in model.transformer.h:
        if hasattr(block.attn, "rotary_gain"):
            block.attn.rotary_gain = yarn_gain(config)
    model.init_rotary_embeddings()
    model.context_policy = resolve_context_policy(config)


def check_extension_data(datasets, validation, old_length, target):
    for name, groups in (("training", datasets.values()), ("validation", [validation])):
        if not any(len(example[0][0]) == target for group in groups for example in group):
            raise ValueError(
                f"Context extension from {old_length} needs a {name} sample covering {target} tokens"
            )
