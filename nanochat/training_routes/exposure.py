"""Measure sequences actually consumed by completed CPT updates."""


class Exposure:
    def __init__(self, limit, saved=None):
        self.limit = limit
        self.counts = {
            "sequences": 0,
            "full_length_sequences": 0,
            "input_tokens": 0,
            "supervised_tokens": 0,
            "fim_sequences": 0,
        }
        if saved is not None:
            self.counts.update(saved)

    def record(self, examples, *, fim=True, splits=None):
        for i, ((ids, labels),) in enumerate(examples):
            if splits is not None:
                prefix = "corpus/" + splits[i] + "/"
                self.counts[prefix + "sequences"] += 1
                self.counts[prefix + "tokens"] += len(ids)
            self.counts["sequences"] += 1
            self.counts["full_length_sequences"] += int(len(ids) == self.limit)
            self.counts["input_tokens"] += len(ids)
            self.counts["supervised_tokens"] += sum(t != -100 for t in labels)
            self.counts["fim_sequences"] += int(fim and labels[0] == -100)

    def register(self, datasets):
        # All ranks must reduce the same keys, even when a split was never drawn locally.
        for name in sorted(datasets):
            for metric in ("sequences", "tokens"):
                self.counts.setdefault(f"corpus/{name}/{metric}", 0)

    def summary(self, group):
        keys = sorted(self.counts)
        totals = group.totals(self.counts[k] for k in keys)
        return {"length": self.limit, **dict(zip(keys, totals, strict=True))}
