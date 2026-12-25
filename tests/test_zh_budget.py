from types import SimpleNamespace

import pytest

from eval.zh_budget import budgeted_steps
from nanochat.engine import GenerationStep


class Stream:
    def __init__(self, chunks, terminal):
        self.tokenizer = SimpleNamespace(decode=lambda ids: "".join(chunks[i] for i in ids))
        self.steps = [GenerationStep([i], [1], [True], [i + 1 < len(chunks)],
                                     [terminal if i + 1 == len(chunks) else None], [i + 1])
                      for i in range(len(chunks))]
        self.draws = 0

    def generate_steps(self, tokens, **kwargs):
        assert tokens == [42] and kwargs["enable_tools"] is False
        for step in self.steps:
            self.draws += 1
            yield step


def test_direct_cap_preserves_boundary_token_and_never_draws_an_extra_step():
    stream = Stream(['{"mode":"', 'direct","st'] + list("eps") + ["x"] * 25, "eos")
    steps = list(budgeted_steps(stream, 17, [42], num_samples=1, enable_tools=False))
    assert stream.draws == len(steps) == 17
    assert steps[-1].next_active == [False] and steps[-1].finish_reason == ["length"]
    assert steps[-1].token_ids == [16] and steps[-1].generated_count == [17]
    assert stream.steps[16].finish_reason == [None]


@pytest.mark.parametrize("stop", ["eos", "bos", "length"])
@pytest.mark.parametrize("count", [10, 17])
def test_native_terminal_wins_at_or_before_cap(stop, count):
    stream = Stream(['{"mode":"direct",'] + ["x"] * (count - 1), stop)
    assert list(budgeted_steps(stream, 17, [42])) == stream.steps


@pytest.mark.parametrize("prefix", ['{"mode":"deep",', '其他{"mode":"direct",', '{"mode":"directly",'])
def test_other_outputs_retain_original_limit(prefix):
    stream = Stream([prefix] + ["x"] * 24, "length")
    assert list(budgeted_steps(stream, 17, [42])) == stream.steps


@pytest.mark.parametrize("limit,options", [(16, {}), (True, {}), (17, {"num_samples": 2}),
                                          (17, {"enable_tools": True})])
def test_invalid_budget_or_decode_mode_never_starts_engine(limit, options):
    stream = Stream(["x"], "eos")
    with pytest.raises(ValueError):
        list(budgeted_steps(stream, limit, [42], **options))
    assert stream.draws == 0
