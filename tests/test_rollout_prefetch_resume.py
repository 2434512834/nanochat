import random
from types import SimpleNamespace

import pytest

from nanochat.rollout import sample_group, stream_groups
from nanochat.training_routes.stage_options import rollout_resume_settings
from tokenizer_test_helpers import make_tokenizer


def test_depth_changes_keep_all_non_scheduler_settings():
    for source in range(5):
        for target in range(5):
            old = dict(group_size=4)
            current = dict(group_size=8)
            if source:
                old.update(prefetch_groups=source, prefetch_rng_version=2)
            if target:
                current.update(prefetch_groups=target, prefetch_rng_version=2)
            assert rollout_resume_settings(current, old) == dict(old, group_size=8)
    legacy = dict(prefetch_groups=2)
    assert rollout_resume_settings(legacy, legacy) == legacy
    with pytest.raises(ValueError, match="original prefetch depth"):
        rollout_resume_settings({}, legacy)
    with pytest.raises(ValueError, match="Unsupported"):
        rollout_resume_settings({}, dict(legacy, prefetch_rng_version=3))
    with pytest.raises(ValueError, match="Unsupported"):
        rollout_resume_settings({}, dict(prefetch_rng_version=2))
    with pytest.raises(ValueError, match="Invalid"):
        rollout_resume_settings({}, dict(prefetch_groups=True))


def test_empty_generation_is_rejected():
    tok = make_tokenizer()
    args = SimpleNamespace(group_size=2, reply_budget=3, verifier="exact")
    model = SimpleNamespace(generate=lambda *args, **kwargs: iter(()))
    with pytest.raises(ValueError, match="Empty rollout"):
        sample_group(model, tok, [([65, 66], [66, 67])], random.Random(7),
                     16, args, None, False, None)


@pytest.mark.parametrize("lengths", [(0, 0, 0), (1, 1, 1), (0, 1, 2), (0, 2, 3), (3, 3, 3)])
def test_mixed_eos_keeps_episode_order_and_sampler(lengths):
    tok = make_tokenizer()
    stop = tok.encode_special("<|assistant_end|>")
    args = SimpleNamespace(group_size=3, reply_budget=3, verifier="exact")
    expected = random.Random(71)
    plans = {}
    examples = []
    for i in range(3):
        prefix = [65] * (i+1)
        examples.append([(prefix + [66], [-100]*i + [66, stop])])
        for length in lengths:
            plans[expected.randrange(2**31)] = (prefix, length)

    class Generator:
        def generate(self, prefix, limit, *, seed, temperature):
            original, length = plans[seed]
            assert prefix == original and limit == 3
            yield from [66] * length
            if length < limit:
                yield stop
                raise AssertionError("Generation continued after EOS")

    def collect(example, rng):
        return sample_group(Generator(), tok, example, rng, 16, args, None, False, None)

    for depth in range(5):
        rng = random.Random(71)
        groups = list(stream_groups(examples, collect, rng, depth, group_size=3))
        assert rng.getstate() == expected.getstate()
        assert len(groups) == 3
        for i, group in enumerate(groups):
            for ((ids, labels), reward), length in zip(group, lengths, strict=True):
                reply = [66]*length + ([stop] if length < 3 else [])
                assert labels == [-100]*i + reply
                assert ids == [65]*(i+1) + reply[:-1]
                assert reward == float(length == 1)


def test_failed_future_does_not_publish_later_rng():
    def collect(index, rng):
        value = rng.randrange(2**31)
        if index == 1:
            raise RuntimeError("invalid group")
        return value

    rng = random.Random(21)
    expected = random.Random(21)
    stream = stream_groups([0, 1, 2], collect, rng, 4, group_size=1)
    assert next(stream) == expected.randrange(2**31)
    with pytest.raises(RuntimeError, match="invalid group"):
        next(stream)
    assert rng.getstate() == expected.getstate()
