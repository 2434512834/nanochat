"""Build a GSM8K holdout record only after scanning actual local SFT prompts."""
import hashlib

from .admission import SplitGuard, parse_training_row, questions


def holdout_keys(dev):
    held = set()
    guard = SplitGuard("distill", held_out=held, include_documents=True)
    for index in range(len(dev)):
        row = dev[index]
        if row is not None:
            guard.check({key: value for key, value in row.items() if key != "split"}, True)
    if not held:
        raise ValueError("Missing holdout prompts")
    return held


def local_proof(datasets, dev, boundary, source_hash, data_hash, *, continual_path=None):
    held = holdout_keys(dev)
    if not data_hash or not source_hash:
        raise ValueError("Missing SFT or GSM8K holdout evidence")
    counts = {}
    primary_train = set()
    for split, dataset in datasets.items():
        count = 0
        for i in range(len(dataset)):
            row = dataset[i]
            if row is None:  # LCCC rejects unusable rows before training.
                continue
            keys = {("prompt", key) for key in questions(row["messages"])}
            if not keys or keys & held:
                raise ValueError(f"Missing prompt or GSM8K dev overlap in local {split} row {i}")
            if continual_path and split == "train":
                primary_train.update(keys)
            count += 1
        if not count:
            raise ValueError(f"No auditable prompts in {split}")
        counts[split] = count
    proof = {
        "version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
        "gsm8k": {"source_split": "train", "source_size": boundary + len(dev),
                  "train_stop": boundary, "dev_start": boundary, "dev_size": len(dev),
                  "source_fingerprint": source_hash},
        "local_overlap_check": {"method": "nfkc-whitespace-v1", "rows": counts,
                                "data_fingerprint": data_hash},
    }
    if continual_path:
        from .continual import files, register

        for name, dataset in datasets.items():
            if name != "train":
                held.update(holdout_keys(dataset))
        inventory = {}
        for domain, split, file in sorted(files(continual_path), key=lambda item: item[1] != "validation"):
            raw = file.read_bytes()
            rows = [parse_training_row(line) for line in raw.splitlines() if line.strip()]
            if not rows:
                raise ValueError(f"Missing continual holdout rows: {file}")
            for row in rows:
                if split == "validation":
                    register(primary_train, {key: value for key, value in row.items() if key != "split"}, False)
                register(held, row, split == "validation")
            inventory.setdefault(domain, {})[split] = hashlib.sha256(raw).hexdigest()
        proof["local_overlap_check"]["continual_files_sha256"] = inventory
    return proof
