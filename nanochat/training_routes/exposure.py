"""Measure sequences actually consumed by completed CPT updates."""
class Exposure:
    def __init__(self, limit, saved=None):
        self.limit = limit
        self.counts = dict(sequences=0, full_length_sequences=0, input_tokens=0,
                           supervised_tokens=0, fim_sequences=0)
        if saved is not None:
            self.counts.update(saved)

    def record(self, examples):
        for ((ids, labels),) in examples:
            self.counts["sequences"] += 1
            self.counts["full_length_sequences"] += int(len(ids) == self.limit)
            self.counts["input_tokens"] += len(ids)
            self.counts["supervised_tokens"] += sum(t != -100 for t in labels)
            self.counts["fim_sequences"] += int(labels[0] == -100)

    def summary(self, group):
        return {"length": self.limit, **{k: group.total(v) for k, v in self.counts.items()}}
