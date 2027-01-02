"""Account for optimizer updates under a training FLOPs budget."""

from nanochat.length_warmup import LengthPlan
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE


def flops_budget_steps(target_flops, flops_per_token, total_batch_size):
    """Count complete updates without rounding a partial step up."""
    if not (0 < target_flops < float("inf")) or flops_per_token <= 0 or total_batch_size <= 0:
        raise ValueError("FLOPs budget, token cost and batch must be positive and finite")
    numerator, denominator = target_flops.as_integer_ratio()
    return numerator // (denominator * flops_per_token * total_batch_size)


class TrainingComputePlan:
    """Price complete optimizer updates using the sequence shapes they execute."""

    def __init__(self, model, batch_size, length_warmup, formula, *, mtp_depth=0):
        self.maximum = model.config.sequence_len
        self.batch_size = batch_size
        self.rows, remainder = divmod(batch_size, self.maximum)
        if self.rows < 1 or remainder:
            raise ValueError("FLOPs budget requires complete sequence rows")
        self.length_plan = LengthPlan.parse(length_warmup, self.maximum, None, batch_size) if length_warmup else None
        self.stages = self.length_plan.stages if self.length_plan else ((0, self.maximum),)
        lengths = {size for _, length in self.stages for size in (length, self.maximum % length) if size}
        self.row_costs = {}
        for length in sorted(lengths):
            if formula == LEGACY_FLOPS_ESTIMATE:
                cost = model.estimate_flops(sequence_len=length) * length
            else:
                report = model.compute_estimate_report(length, formula=formula, mtp_depth=mtp_depth)
                cost = report["estimated_flops"]
                if cost is None:
                    raise ValueError(f"Incomplete logical FLOPs estimate: {', '.join(report['unestimated'])}")
            self.row_costs[length] = cost

    def update_cost(self, step):
        length = self.length_plan.active(step) if self.length_plan else self.maximum
        full, tail = divmod(self.maximum, length)
        row_cost = full * self.row_costs[length] + self.row_costs.get(tail, 0)
        return self.rows * row_cost

    def total_cost(self, steps):
        return sum((min(stop, steps) - start) * self.update_cost(start)
                   for (start, _), (stop, _) in zip(self.stages, self.stages[1:] + ((steps, None),))
                   if start < steps)

    def budget_steps(self, target_flops):
        if not 0 < target_flops < float("inf"):
            raise ValueError("FLOPs budget must be positive and finite")
        numerator, denominator = target_flops.as_integer_ratio()
        remaining = numerator // denominator
        for index, (start, _) in enumerate(self.stages):
            cost = self.update_cost(start)
            count = remaining // cost
            if index + 1 == len(self.stages):
                return start + count
            span = self.stages[index + 1][0] - start
            if count < span:
                return start + count
            remaining -= span * cost
