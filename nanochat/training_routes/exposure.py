"""Measure sequences actually consumed by completed CPT updates."""
from bisect import bisect_right


class Exposure:
    def __init__(self, limit, saved=None, *, domain_supervision=False, primary=False):
        self.limit = limit
        self.domain_supervision = domain_supervision
        self.primary = primary
        # Scratch space only. Resume reconstructs coverage from global counters
        # and the same frozen document order, never from prefetched samples.
        self.coverage = {}
        self.counts = {
            "sequences": 0,
            "full_length_sequences": 0,
            "input_tokens": 0,
            "supervised_tokens": 0,
            "fim_sequences": 0,
        }
        if primary:
            self.counts["train_full_length_sequences"] = 0
        if saved is not None:
            self.counts.update(saved)

    def record(self, examples, *, fim=True, splits=None, supervised_counts=None):
        if supervised_counts is not None and len(supervised_counts) != len(examples):
            raise ValueError("CPT supervision counts must match the committed examples")
        for i, ((ids, labels),) in enumerate(examples):
            supervised = (sum(t != -100 for t in labels) if supervised_counts is None
                          else supervised_counts[i])
            if type(supervised) is not int or not 0 <= supervised <= len(labels):
                raise ValueError("Invalid committed CPT supervision count")
            if splits is not None:
                prefix = "corpus/" + splits[i] + "/"
                self.counts[prefix + "sequences"] += 1
                self.counts[prefix + "tokens"] += len(ids)
                if self.domain_supervision:
                    self.counts[prefix + "supervised_tokens"] += supervised
                if self.primary and splits[i] == "train":
                    self.counts["train_full_length_sequences"] += int(len(ids) == self.limit)
            self.counts["sequences"] += 1
            self.counts["full_length_sequences"] += int(len(ids) == self.limit)
            self.counts["input_tokens"] += len(ids)
            self.counts["supervised_tokens"] += supervised
            self.counts["fim_sequences"] += int(fim and labels[0] == -100)

    def register(self, datasets):
        # All ranks must reduce the same keys, even when a split was never drawn locally.
        metrics = ("sequences", "tokens", "supervised_tokens") if self.domain_supervision else ("sequences", "tokens")
        for name in sorted(datasets):
            for metric in metrics:
                self.counts.setdefault(f"corpus/{name}/{metric}", 0)

    def summary(self, group):
        keys = sorted(self.counts)
        totals = group.totals(self.counts[k] for k in keys)
        return {"length": self.limit, **dict(zip(keys, totals, strict=True))}


class _DocumentPrefix:
    """Coverage of a committed first-pass prefix over frozen document ends."""
    def __init__(self, ends, layout):
        self.ends = ends
        self.layout = layout
        self.bits = bytearray((len(ends) + 7) // 8)
        self.draws = self.unique = 0

    def advance(self, draws):
        _, size, start, stride = self.layout
        index = (start + self.draws * stride) % size
        for _ in range(self.draws, draws):
            row = bisect_right(self.ends, index)
            byte, bit = divmod(row, 8)
            flag = 1 << bit
            if not self.bits[byte] & flag:
                self.bits[byte] |= flag
                self.unique += 1
            index += stride
            if index >= size:
                index -= size
        self.draws = draws
        return self.unique


def document_coverage(ends, sampler, name, draws, *, coverage=None):
    """Count physical JSONL rows in committed fair draws, including all ranks.

    Rank r draws global offsets r, r+world_size, ... in the same permutation.
    A row is covered once any window was updated. After one pass all rows
    have appeared. Reconstruct the prefix without reading any token payload.
    """
    size = ends[-1]
    if not draws or draws >= size or len(ends) == size:
        unique = min(draws, len(ends))
        if coverage is not None:
            coverage.pop(name, None)
    else:
        # Only the first permutation can introduce unseen documents. Once it
        # completes, all subsequent reports use the constant-time case above.
        start, stride = sampler.permutation(name, size, 0)
        layout = (len(ends), size, start, stride)
        progress = coverage.get(name) if coverage is not None else None
        if (progress is None or progress.ends is not ends or progress.layout != layout
                or draws < progress.draws):
            progress = _DocumentPrefix(ends, layout)
            if coverage is not None:
                coverage[name] = progress
        unique = progress.advance(draws)
    return dict(documents=len(ends), unique_documents=unique, repeated_documents=draws - unique,
                repeat_ratio=(draws - unique) / draws if draws else 0.,
                dataset_coverage=unique / len(ends), windows=size, unique_windows=min(draws, size),
                repeated_windows=max(0, draws-size), window_epochs=draws / size)


def supervision_report(summary, windows, sampler, args, update, *, coverage=None):
    target = args.min_supervised_tokens
    actual = summary["supervised_tokens"]
    final = update == args.steps
    if final and actual < target:
        raise ValueError(f"CPT supervision below budget: {actual} < {target}")
    report = dict(planned_tokens=target, consumed_tokens=summary["input_tokens"],
                  supervised_tokens=actual, masked_tokens=summary["input_tokens"] - actual,
                  optimizer_update_tokens=actual, skipped_updates=0,
                  successful_updates=update, effective_batch_tokens=actual / update)
    if hasattr(args, "accumulation_steps"):
        windows_per_update, remainder = divmod(summary["sequences"], update)
        if remainder or not windows_per_update or windows_per_update % args.accumulation_steps:
            raise ValueError("Inconsistent committed CPT windows and gradient accumulation")
        report.update(global_windows=windows_per_update, accumulation_steps=args.accumulation_steps)
    if hasattr(args, "min_train_tokens"):
        main = summary["corpus/train/supervised_tokens"]
        report.update(primary_tokens=main, planned_primary_tokens=args.min_train_tokens)
        if final and main < args.min_train_tokens:
            raise ValueError(f"Primary CPT supervision below budget: {main} < {args.min_train_tokens}")
    if windows.documents is not None:
        report["sources"] = sources = {}
        for name, ends in windows.documents.items():
            prefix = f"corpus/{name}/"
            draws = summary[prefix + "sequences"]
            sources[name] = dict(document_coverage(ends, sampler, name, draws, coverage=coverage),
                                 consumed_tokens=summary[prefix + "tokens"],
                                 supervised_tokens=summary[prefix + "supervised_tokens"])
        for key in ("unique_documents", "repeated_documents", "dataset_coverage", "repeat_ratio"):
            report[key] = sources["train"][key]
        if final and report["dataset_coverage"] < args.min_train_coverage:
            raise ValueError("Primary CPT document coverage below budget")
        if hasattr(args, "max_train_repeat_ratio"):
            report["max_train_repeat_ratio"] = args.max_train_repeat_ratio
            if final and report["repeat_ratio"] > args.max_train_repeat_ratio:
                raise ValueError("Primary CPT document repeat ratio exceeds budget")
    return report
