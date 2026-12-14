"""Conservative and explicitly validated context behavior."""

from types import SimpleNamespace

import pytest
import torch

from nanochat.context_policy import resolve_context_policy
from nanochat.core_eval import evaluate_example
from scripts.chat_eval import _preflight_task_context


class Buffer:
    def __init__(self, length):
        self.length = length

    def size(self, dimension):
        assert dimension == 1
        return self.length


def model(*, train=4, long_window=4, rope=16, backend="sdpa", kv_max=None):
    return SimpleNamespace(
        config=SimpleNamespace(sequence_len=train, long_window=long_window, short_window=2),
        window_sizes=[(2, 0), (long_window, 0)],
        cos=Buffer(rope), sin=Buffer(rope), attention_backend=backend,
        kv_cache_max_len=kv_max,
    )


@pytest.mark.parametrize("metadata", [None, {}, {"context_policy": {"validated_context_len": None}}])
def test_unvalidated_new_and_old_checkpoints_use_training_length(metadata):
    loaded = model()
    policy = resolve_context_policy(loaded.config, metadata)
    assert (policy.train_context_len, policy.validated_context_len, policy.runtime_max_len) == (4, None, 4)
    policy.check_request(3, 1, model=loaded)
    with pytest.raises(ValueError, match="above context limit"):
        policy.check_request(3, 2, model=loaded)


def test_zero_generation_budget_checks_prompt_without_model_forward():
    policy = resolve_context_policy(model().config)
    policy.check_request(4, 0)
    with pytest.raises(ValueError, match="above context limit"):
        policy.check_request(5, 0)


def test_product_limit_still_counts_last_emitted_token():
    loaded = model(long_window=4, rope=4, kv_max=4)
    policy = resolve_context_policy(loaded.config)
    policy.check_request(3, 1, model=loaded)
    # The model could process four positions and predict one more token, but
    # the product policy deliberately limits the complete sequence to four.
    with pytest.raises(ValueError, match="above context limit"):
        policy.check_request(4, 1, model=loaded)


def test_generation_physical_capacity_excludes_last_emitted_token():
    loaded = model(long_window=7, rope=7, kv_max=7)
    policy = resolve_context_policy(loaded.config, validation_mode=True, candidate_max_len=8)
    # Five prompt tokens and three emitted tokens form an eight-token output,
    # but the model processes only seven positions to produce that output.
    policy.check_request(5, 3, model=loaded)
    with pytest.raises(ValueError, match="cos capacity"):
        policy.check_sequence_len(8, model=loaded)


def test_final_left_window_counts_current_position():
    loaded = model(long_window=7, rope=8, kv_max=8)
    policy = resolve_context_policy(loaded.config, validation_mode=True, candidate_max_len=8)
    policy.check_sequence_len(8, model=loaded)  # seven earlier keys plus the current query
    loaded.window_sizes[-1] = (6, 0)
    with pytest.raises(ValueError, match="full-attention window"):
        policy.check_sequence_len(8, model=loaded)


@pytest.mark.parametrize(
    ("restricted", "message"),
    [
        ({"rope": 7}, "cos capacity"),
        ({"kv_max": 7}, "KV cache capacity"),
        ({"long_window": 6}, "full-attention window"),
    ],
)
def test_generation_rejects_when_processed_length_exceeds_capacity(restricted, message):
    settings = {"long_window": 9, "rope": 9, "kv_max": 9, **restricted}
    loaded = model(**settings)
    policy = resolve_context_policy(loaded.config, validation_mode=True, candidate_max_len=9)
    with pytest.raises(ValueError, match=message):
        policy.check_request(6, 3, model=loaded)  # nine emitted-sequence tokens, eight processed


def test_unvalidated_metadata_cannot_raise_default_limit():
    with pytest.raises(ValueError, match="matching validated"):
        resolve_context_policy(model().config, {"context_policy": {
            "train_context_len": 4, "validated_context_len": None, "runtime_max_len": 5,
        }})


@pytest.mark.parametrize("recorded_length", [3, 5])
def test_training_length_must_match_saved_model_config(recorded_length):
    with pytest.raises(ValueError, match="must equal config.sequence_len"):
        resolve_context_policy(model().config, {"train_context_len": recorded_length})


def test_validation_candidate_needs_explicit_mode_and_technical_capacity():
    loaded = model(long_window=8, rope=8, kv_max=8)
    with pytest.raises(ValueError, match="requires candidate_max_len"):
        resolve_context_policy(loaded.config, validation_mode=True)
    policy = resolve_context_policy(loaded.config, validation_mode=True, candidate_max_len=8)
    assert policy.runtime_max_len == 8
    policy.check_request(5, 3, model=loaded)
    assert resolve_context_policy(loaded.config).runtime_max_len == 4


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"long_window": 4}, "full-attention window"),
        ({"rope": 7}, "cos capacity"),
        ({"kv_max": 7}, "KV cache capacity"),
        ({"backend": None}, "attention backend"),
    ],
)
def test_validation_candidate_rejects_incompatible_model(kwargs, message):
    settings = {"long_window": 8, **kwargs}
    loaded = model(**settings)
    policy = resolve_context_policy(loaded.config, validation_mode=True, candidate_max_len=8)
    with pytest.raises(ValueError, match=message):
        policy.check_sequence_len(8, model=loaded)


def test_validated_default_requires_bound_record_and_matching_model():
    loaded = model(long_window=8, rope=8)
    record = {
        "protocol_version": "local-context-v1",
        "validated_context_len": 8,
        "checkpoint_id": "checkpoint-a",
        "window_sizes": [[2, 0], [8, 0]],
        "rope_capacity": 8,
        "attention_backend": "sdpa",
    }
    metadata = {"checkpoint_id": "checkpoint-a", "context_policy": {
        "train_context_len": 4, "validated_context_len": 8,
        "runtime_max_len": 8, "validation_record": record,
    }}
    policy = resolve_context_policy(loaded.config, metadata)
    policy.check_sequence_len(8, model=loaded)
    loaded.window_sizes[-1] = (7, 0)
    with pytest.raises(ValueError, match="validation record"):
        policy.check_sequence_len(8, model=loaded)


def test_validated_record_cannot_be_copied_to_other_weights():
    loaded = model(long_window=8, rope=8)
    metadata = {"checkpoint_id": "checkpoint-b", "context_policy": {
        "validated_context_len": 8, "runtime_max_len": 8,
        "validation_record": {
            "protocol_version": "local-context-v1", "validated_context_len": 8,
            "checkpoint_id": "checkpoint-a",
            "window_sizes": [[2, 0], [8, 0]], "rope_capacity": 8,
            "attention_backend": "sdpa",
        },
    }}
    policy = resolve_context_policy(loaded.config, metadata)
    with pytest.raises(ValueError, match="checkpoint_id"):
        policy.check_sequence_len(8, model=loaded)


def test_validated_length_alone_does_not_raise_default_limit():
    policy = resolve_context_policy(model().config, {"validated_context_len": 8})
    assert policy.runtime_max_len == 4
    with pytest.raises(ValueError, match="validation_record"):
        resolve_context_policy(model().config, {
            "validated_context_len": 8, "runtime_max_len": 8,
        })


def test_core_scoring_rejects_oversized_sequence_before_truncation_or_forward():
    class NoForwardModel:
        config = SimpleNamespace(sequence_len=4)
        max_seq_len = 4  # generic CORE path could otherwise truncate

        def __call__(self, ids):
            raise AssertionError("CORE must reject before model forward")

    class TinyTokenizer:
        def get_bos_token_id(self):
            return 0

        def __call__(self, prompts, prepend=None):
            return [[prepend, *map(ord, prompt)] for prompt in prompts]

    with pytest.raises(ValueError, match="CORE scoring requires"):
        evaluate_example(
            0, NoForwardModel(), TinyTokenizer(),
            [{"context": "ab", "continuation": "cd"}], torch.device("cpu"),
            {"task_type": "language_modeling", "num_fewshot": 0,
             "continuation_delimiter": " "},
        )


def test_chat_eval_preflight_reports_all_oversized_samples_without_scoring():
    class Tokenizer:
        def render_for_completion(self, conversation, *, max_tokens=2048):
            assert max_tokens is None
            return [1] * conversation["length"]

    loaded = model()
    policy = resolve_context_policy(loaded.config)
    cases = [{"length": 2}, {"length": 5}, {"length": 6}]
    with pytest.raises(ValueError, match=r"2/3 selected examples.*No examples were skipped"):
        _preflight_task_context(cases, Tokenizer(), loaded, policy, 3, 1)
