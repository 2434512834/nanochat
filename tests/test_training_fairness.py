import json

from nanochat.training_routes.fairness import FairSampler
from scripts.indexer_train import document_windows


def test_weighted_coverage_resume_and_zero_weight():
    queue = FairSampler(17)

    def draw(q):
        name = q.choose(("main", "small", "disabled"), (3, 1, 0))
        return name, q.index(name, 6 if name == "main" else 2)

    prefix = [draw(queue) for _ in range(3)]
    snapshot = queue.snapshot()
    tail = [draw(queue) for _ in range(5)]
    restored = FairSampler(17, json.loads(json.dumps(snapshot)))
    assert [draw(restored) for _ in range(5)] == tail
    assert queue.report() == restored.report()
    assert queue.report()["source_share"] == {"main": .75, "small": .25}
    for source, n in (("main", 6), ("small", 2)):
        assert sorted(i for name, i in prefix + tail if name == source) == list(range(n))
    assert queue.report()["max_source_wait_draws"]["small"] <= 3


def test_distributed_fair_pass():
    ranks = [FairSampler(17) for _ in range(3)]
    indices = [queue.index("main", 7, rank, 3) for _ in range(7) for rank, queue in enumerate(ranks)]
    for start in range(0, 21, 7):
        assert sorted(indices[start:start + 7]) == list(range(7))


def test_indexer_preserves_each_next_token_once():
    for size in range(2, 30):
        tokens = list(range(size))
        windows = list(document_windows(tokens, 5, True))
        assert all(2 <= len(w) <= 5 for w in windows)
        assert [t for window in windows for t in window[1:]] == tokens[1:]
        assert list(document_windows(tokens, 5, False)) == [tokens[:5]]
