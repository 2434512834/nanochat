"""Build a GSM8K holdout record only after scanning actual local SFT prompts."""
from .admission import questions


def local_proof(datasets, dev, boundary, source_hash, data_hash):
    held = {key for i in range(len(dev)) for key in questions(dev[i]["messages"])}
    if not held or not data_hash or not source_hash:
        raise ValueError("Missing SFT or GSM8K holdout evidence")
    counts = {}
    for split, dataset in datasets.items():
        count = 0
        for i in range(len(dataset)):
            row = dataset[i]
            if row is None:  # LCCC rejects unusable rows before training.
                continue
            keys = set(questions(row["messages"]))
            if not keys or keys & held:
                raise ValueError(f"Missing prompt or GSM8K dev overlap in local {split} row {i}")
            count += 1
        if not count:
            raise ValueError(f"No auditable prompts in {split}")
        counts[split] = count
    return {
        "version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
        "gsm8k": {"source_split": "train", "source_size": boundary + len(dev),
                  "train_stop": boundary, "dev_start": boundary, "dev_size": len(dev),
                  "source_fingerprint": source_hash},
        "local_overlap_check": {"method": "nfkc-whitespace-v1", "rows": counts,
                                "data_fingerprint": data_hash},
    }
