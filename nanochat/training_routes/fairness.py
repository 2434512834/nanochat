"""Weighted source service and per-source shuffled passes without replacement."""
import math
import random


class FairSampler:
    def __init__(self, seed, state=None):
        self.seed = seed
        self.restore(state or {})

    def restore(self, state):
        self.counts = dict(state.get("counts", {}))
        self.credit = dict(state.get("credit", {}))
        self.last = dict(state.get("last", {}))
        self.max_gap = dict(state.get("max_gap", {}))
        self.turn = sum(self.counts.values())

    def snapshot(self):
        return {name: getattr(self, name).copy() for name in ("counts", "credit", "last", "max_gap")}

    def choose(self, names, weights):
        total = sum(weights)
        active = []
        for name, weight in zip(names, weights, strict=True):
            if weight > 0:
                active.append(name)
                self.credit[name] = self.credit.get(name, 0.) + weight / total
        winner = max(active, key=self.credit.get)
        self.credit[winner] -= 1
        return winner

    def index(self, name, size, rank=0, world_size=1):
        # A coprime stride visits every index once, including for disk-backed datasets.
        count = self.counts.get(name, 0)
        epoch, offset = divmod(count * world_size + rank, size)
        rng = random.Random(f"{self.seed}:{name}:{epoch}")
        start = rng.randrange(size)
        stride = rng.randrange(1, size + 1)
        while math.gcd(stride, size) != 1:
            stride = stride % size + 1
        self.counts[name] = count + 1
        self.max_gap[name] = max(self.max_gap.get(name, 0), self.turn - self.last.get(name, 0))
        self.turn += 1
        self.last[name] = self.turn
        return (start + offset * stride) % size

    def report(self):
        return {"source_share": {k: v / self.turn for k, v in self.counts.items()},
                "max_source_wait_draws": self.max_gap.copy(), "examples": self.turn}
