"""Explicit CPT context migration. Never alter the source checkpoint."""
from dataclasses import replace

from nanochat.context_policy import resolve_context_policy
from nanochat.model_config import validate_model_config


def extension_config(source, length, method):
    if length <= source.sequence_len:
        raise ValueError("Extended context must exceed the source sequence length")
    mode = method if method != "auto" else (
        "linear" if source.rope_mode == "native" else source.rope_mode)
    if source.rope_mode != "native" and mode != source.rope_mode:
        raise ValueError("Cannot change the scaling family of an already scaled checkpoint")
    factor = 1.0 if mode == "native" else source.rope_factor * length / source.sequence_len
    window = None if source.long_window is None else max(source.long_window, length)
    result = replace(source, sequence_len=length, long_window=window,
                     rope_mode=mode, rope_factor=factor)
    validate_model_config(result)
    return result


def apply_extension(model, config):
    model.config = config
    model.window_sizes = model._compute_window_sizes(config)
    model.rotary_seq_len = config.sequence_len * 10
    model.init_rotary_embeddings()
    model.configure_attention_backend(model.get_device())
    model.context_policy = resolve_context_policy(config)


def check_extension_data(datasets, validation, old_length, target):
    for name, groups in (("training", datasets.values()), ("validation", [validation])):
        if not any(len(example[0][0]) == target for group in groups for example in group):
            raise ValueError(f"Context extension from {old_length} needs a {name} sample "
                             f"covering {target} tokens")
