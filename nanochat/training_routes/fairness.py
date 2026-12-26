"""Weighted source service and per-source shuffled passes without replacement."""
import math
import random


def checked_weight_total(weights):
    """Reject positive tasks that collapse in double-precision choice intervals."""
    try:
        if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Task weights must be finite and nonnegative")
        total = sum(weights)
        if not 0 < total < math.inf:
            raise ValueError("Task weights need a positive finite sum")
        prefix = 0.
        for w in weights:
            if w and (w / total < 2. ** -53 or prefix + w == prefix):
                raise ValueError("Positive task weight is below sampling resolution")
            prefix += w
    except OverflowError as exc:
        raise ValueError("Task weights exceed sampling range") from exc
    return total


class FairSampler:
    def __init__(self, seed, state=None):
        self.seed = seed
        self.restore(state or {})

    def restore(self, state):
        # Derived locally from the seed and committed draw count. A producer
        # may be several windows ahead of the consumer at checkpoint time.
        self._passes = {}
        self.counts = dict(state.get("counts", {}))
        self.credit = dict(state.get("credit", {}))
        self.last = dict(state.get("last", {}))
        self.max_gap = dict(state.get("max_gap", {}))
        self.turn = sum(self.counts.values())

    def snapshot(self):
        return {name: getattr(self, name).copy() for name in ("counts", "credit", "last", "max_gap")}

    def choose(self, names, weights):
        total = checked_weight_total(weights)
        active = []
        for name, weight in zip(names, weights, strict=True):
            if weight > 0:
                active.append(name)
                self.credit[name] = self.credit.get(name, 0.) + weight / total
        winner = max(active, key=self.credit.get)
        self.credit[winner] -= 1
        return winner

    def permutation(self, name, size, epoch):
        rng = random.Random(f"{self.seed}:{name}:{epoch}")
        start = rng.randrange(size)
        stride = rng.randrange(1, size + 1)
        while math.gcd(stride, size) != 1:
            stride = stride % size + 1
        return start, stride

    def index(self, name, size, rank=0, world_size=1):
        # A coprime stride visits every index once, including for disk-backed datasets.
        if (not all(type(x) is int for x in (size, rank, world_size))
                or size < 1 or not 0 <= rank < world_size):
            raise ValueError("Invalid dataset size or sampler rank")
        count = self.counts.get(name, 0)
        epoch, offset = divmod(count * world_size + rank, size)
        key = (self.seed, size, epoch)
        cached = self._passes.get(name)
        if cached is None or cached[0] != key:
            cached = self._passes[name] = (key, self.permutation(name, size, epoch))
        start, stride = cached[1]
        self.counts[name] = count + 1
        self.max_gap[name] = max(self.max_gap.get(name, 0), self.turn - self.last.get(name, 0))
        self.turn += 1
        self.last[name] = self.turn
        return (start + offset * stride) % size

    def report(self):
        return {"source_share": {k: v / self.turn for k, v in self.counts.items()},
                "max_source_wait_draws": self.max_gap.copy(), "examples": self.turn}
