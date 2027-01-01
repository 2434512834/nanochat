"""Partition fixed-budget BASE batches without touching loader state or labels."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LengthPlan:
    stages: tuple
    batch: int
    maximum: int

    @classmethod
    def parse(cls, value, maximum, steps, batch):
        # e.g. steps:0=2048,40=4096,80=8192,120=12288
        unit, _, entries = value.partition(":")
        if unit not in ("steps", "tokens") or not entries:
            raise ValueError("expected steps:0=L,... or tokens:0=L,...")
        stages = []
        for pair in entries.split(","):
            start, length = map(int, pair.split("="))
            if unit == "tokens":
                if start % batch:
                    raise ValueError("token threshold must align with a successful global update")
                start //= batch
            if not 2 <= length <= maximum or start < 0 or (
                    stages and (start <= stages[-1][0] or length <= stages[-1][1])):
                raise ValueError("need increasing context stages within the update budget")
            stages.append((start, length))
        if stages[0][0] or stages[-1][1] != maximum or batch % maximum:
            raise ValueError("need step zero, final maximum and divisible global batch")
        plan = cls(tuple(stages), batch, maximum)
        if steps is not None:
            plan.validate_horizon(steps)
        return plan

    def validate_horizon(self, steps):
        if self.stages[-1][0] >= steps:
            raise ValueError("need increasing context stages within the update budget")

    def active(self, step):
        return next(length for start, length in reversed(self.stages) if step >= start)

    def state(self, step):
        counts = {}
        for (start, length), (stop, _) in zip(self.stages, self.stages[1:]+((step, None),)):
            if step <= start:
                break
            updates = min(stop, step)-start
            full, tail = divmod(self.maximum, length)
            rows = updates * (self.batch // self.maximum)
            for size, n in ((length, full), (tail, 1)):
                if size:
                    counts[str(size)] = counts.get(str(size), 0)+rows*size*n
        return dict(next_length=self.active(step), input_tokens=counts)

    def split(self, step, x, y, document_ids=None):
        length = self.active(step)
        # Merge equal-length slices in B. A non-divisor (8192 of 12288)
        # produces a separate tail backward under the same global denominator.
        cut = self.maximum // length * length
        for lo, hi, size in ((0, cut, length), (cut, self.maximum, self.maximum-cut)):
            if hi > lo:
                bx, by = (tensor[:, lo:hi].reshape(-1, size) for tensor in (x, y))
                docs = document_ids[:, lo:hi].reshape(-1, size) if document_ids is not None else None
                yield bx, by, docs
