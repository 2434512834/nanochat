"""
Base class for all Tasks.
A Task is basically a dataset of conversations, together with some
metadata and often also evaluation criteria.
Example tasks: MMLU, ARC-Easy, ARC-Challenge, GSM8K, HumanEval, SmolTalk.
"""

import os
import random
import urllib.request
import tempfile
import shutil
import errno
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from nanochat.common import get_base_dir
from nanochat.offline import offline_enabled
from nanochat.disk_preflight import check_free_space
from nanochat.run_identity import _write_json_atomic
from nanochat.task_cache_integrity import file_sha256, shard_issue
from nanochat.training_routes.admission import parse_training_json



class HubDataset:
    """
    Minimal stand-in for a HuggingFace datasets Dataset: wraps a pyarrow
    Table and offers lazy row access and a seeded shuffle.
    """

    def __init__(self, table, permutation=None):
        self.table = table
        self.permutation = permutation

    def __len__(self):
        return self.table.num_rows

    def shuffle(self, seed):
        # matches datasets.Dataset.shuffle(seed=seed) exactly, row order comes out identical
        permutation = np.random.default_rng(seed).permutation(len(self))
        return HubDataset(self.table, permutation)

    def __getitem__(self, index):
        physical_index = index if self.permutation is None else int(self.permutation[index])
        row = {column: self.table[column][physical_index].as_py() for column in self.table.column_names}
        return row


def _download_shard(url, destination, repo_id):
    staged_path = None
    try:
        with urllib.request.urlopen(url) as response:
            raw_size = getattr(response, "headers", {}).get("Content-Length")
            size = int(raw_size) if raw_size and raw_size.isdecimal() else None
            check_free_space(destination, size or 0, label=f"task shard {repo_id}/{destination.name}")
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.",
                                             suffix=".tmp", delete=False) as stream:
                staged_path = Path(stream.name)
                shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)
                actual = stream.tell()
                if size is not None and actual != size:
                    raise OSError(f"Incomplete task shard {destination}: expected {size} bytes, read {actual}")
                stream.flush()
                os.fsync(stream.fileno())
        pq.read_metadata(staged_path)
        record = {"size": actual, "sha256": file_sha256(staged_path)}
        os.replace(staged_path, destination)
        return record
    except OSError as error:
        if error.errno == errno.ENOSPC:
            raise OSError(errno.ENOSPC, f"Disk filled while downloading task shard {destination}", destination) from error
        raise
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def _cache_hub_shards(manifest_path, repo_id, subset, split):
    listing_url = f"https://huggingface.co/api/datasets/{repo_id}/parquet/{subset}/{split}"
    with urllib.request.urlopen(listing_url) as response:
        urls = parse_training_json(response.read())
    if not isinstance(urls, list) or not urls or any(not isinstance(url, str) or not url for url in urls):
        raise ValueError(f"Invalid Hub Parquet listing for {repo_id}/{subset}/{split}")

    directory = manifest_path.parent
    progress = directory / ".download.json"
    try:
        previous = parse_training_json(progress.read_bytes())
    except (FileNotFoundError, ValueError):
        previous = {}
    integrity = {}
    if isinstance(previous, dict) and previous.get("urls") == urls and isinstance(previous.get("integrity"), dict):
        integrity = previous["integrity"]

    names = [f"{index:05d}.parquet" for index in range(len(urls))]
    for name, url in zip(names, urls):
        if shard_issue(directory, name, integrity) is not None:
            print(f"Downloading {url} ...")
            integrity[name] = _download_shard(url, directory / name, repo_id)
            _write_json_atomic(progress, {"urls": urls, "integrity": integrity})
    _write_json_atomic(manifest_path, {
        "cache_version": 1, "repo_id": repo_id, "subset": subset, "split": split,
        "files": names, "integrity": {name: integrity[name] for name in names},
    })
    progress.unlink(missing_ok=True)


def load_hub_dataset(repo_id, subset="default", split="train"):
    """
    Minimal stand-in for HuggingFace datasets.load_dataset(repo_id, subset, split=split).
    Every dataset on the hub has an auto-generated parquet export. We list the parquet
    shards via the hub API, download them (once) into the local cache directory, and
    read them with pyarrow. Under torchrun, only one rank downloads, the others wait.
    """
    base_dir = get_base_dir()
    slug = repo_id.replace("/", "--")
    shards_dir = os.path.join(base_dir, "task_data", slug, subset, split)
    # the manifest is written last, so its existence means the download completed
    manifest_path = os.path.join(shards_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        if offline_enabled():
            raise FileNotFoundError(
                f"Task dataset {repo_id}/{subset}/{split} is missing {manifest_path}; "
                "NANOCHAT_OFFLINE=1 forbids downloading it"
            )
        os.makedirs(shards_dir, exist_ok=True)
        with FileLock(manifest_path + ".lock"):
            # only a single rank acquires the lock and downloads, the others block
            # here and then skip the download because they recheck the manifest
            if not os.path.exists(manifest_path):
                _cache_hub_shards(Path(manifest_path), repo_id, subset, split)
    manifest = parse_training_json(Path(manifest_path).read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("cache_version") != 1
            or manifest.get("repo_id") != repo_id or manifest.get("subset") != subset
            or manifest.get("split") != split):
        raise ValueError(f"Task dataset cache version or identity mismatch at {manifest_path}")
    filenames = manifest.get("files")
    if (not isinstance(filenames, list) or not filenames
            or any(not isinstance(name, str) or Path(name).name != name or not name.endswith(".parquet")
                   or "/" in name or "\\" in name for name in filenames)
            or len(filenames) != len(set(filenames))):
        raise ValueError(f"Invalid task dataset manifest at {manifest_path}")
    shard_paths = [os.path.join(shards_dir, filename) for filename in filenames]
    issues = [issue for filename in filenames
              if (issue := shard_issue(shards_dir, filename, manifest.get("integrity"))) is not None]
    if issues:
        mode = "NANOCHAT_OFFLINE=1" if offline_enabled() else "cache is incomplete"
        if any(issue.startswith("missing") for issue in issues):
            raise FileNotFoundError(f"Task dataset {repo_id}/{subset}/{split}: {issues}; {mode}")
        raise ValueError(f"Task dataset {repo_id}/{subset}/{split}: {issues}; {mode}")
    tables = [pq.read_table(path) for path in shard_paths]
    table = pa.concat_tables(tables)
    return HubDataset(table)


class Task:
    """
    Base class of a Task. Allows for lightweight slicing of the underlying dataset.
    """

    def __init__(self, start=0, stop=None, step=1):
        # allows a lightweight logical view over a dataset
        if type(start) is not int or start < 0:
            raise ValueError("Task start must be a nonnegative integer")
        if stop is not None and (type(stop) is not int or stop < start):
            raise ValueError("Task stop must be an integer no smaller than start")
        if type(step) is not int or step < 1:
            raise ValueError("Task step must be a positive integer")
        self.start = start
        self.stop = stop # could be None here
        self.step = step

    @property
    def eval_type(self):
        # one of 'generative' | 'categorical'
        raise NotImplementedError

    def num_examples(self):
        raise NotImplementedError

    def get_example(self, index):
        raise NotImplementedError

    def __len__(self):
        available = self.num_examples()
        stop = available if self.stop is None else min(self.stop, available)
        return len(range(self.start, stop, self.step))

    def __getitem__(self, index: int):
        if type(index) is not int:
            raise TypeError("Task index must be an integer")
        if not 0 <= index < len(self):
            raise IndexError(f"Task index {index} is outside the selected view")
        return self.get_example(self.start + index * self.step)

    def evaluate(self, problem, completion):
        raise NotImplementedError


class TaskMixture(Task):
    """
    For SFT Training it becomes useful to train on a mixture of datasets.
    Fun trick: if you wish to oversample any task, just pass it in multiple times in the list.
    """

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        # tasks is a list of Task objects
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)
        # Build list of all (task_idx, local_idx) pairs
        self.index_map = []
        for task_idx, task_length in enumerate(self.lengths):
            for local_idx in range(task_length):
                self.index_map.append((task_idx, local_idx))
        # Deterministically shuffle to mix tasks throughout training
        rng = random.Random(42)
        rng.shuffle(self.index_map)
        # Note: this is not the most elegant or best solution, but it's ok for now

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        """
        Access conversations according to a deterministic shuffle of all examples.
        This ensures tasks are mixed throughout training, regardless of dataset size.
        """
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for mixture with {self.num_conversations} conversations"
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx]


class TaskSequence(Task):
    """
    For SFT Training sometimes we want to sequentially train on a list of tasks.
    This is useful for cases that require a training curriculum.
    """

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for sequence with {self.num_conversations} conversations"
        for task_idx, task_length in enumerate(self.lengths):
            if index < task_length:
                return self.tasks[task_idx][index]
            index -= task_length


def render_mc(question, letters, choices):
    """
    The common multiple choice rendering format we will use.

    Note two important design decisions:
    1)
    Bigger models don't care as much, but smaller models prefer to have
    the letter *after* the choice, which results in better binding.
    2)
    There is no whitespace between the delimiter (=) and the letter.
    This is actually critical because the tokenizer has different token ids
    for " A" vs. "A". The assistant responses will be just the letter itself,
    i.e. "A", so it is important that here in the prompt it is the exact same
    token, i.e. "A" with no whitespace before it. Again, bigger models don't care
    about this too much, but smaller models do care about some of these details.
    """
    query = f"Multiple Choice question: {question}\n"
    query += "".join([f"- {choice}={letter}\n" for letter, choice in zip(letters, choices)])
    query += "\nRespond only with the letter of the correct answer."
    return query


if __name__ == "__main__":
    # very lightweight test of slicing
    from eval.mmlu import MMLU

    ds = MMLU(subset="all", split="auxiliary_train")
    print("Length of MMLU: ", len(ds))
    ex = ds[5]
    print("5th example: ", ex)

    ds = MMLU(subset="all", split="auxiliary_train", start=5, stop=10)
    print("Length of sliced MMLU[5:10]: ", len(ds))
    print("0th example of sliced MMLU: ", ds[0])

    print("They match: ", ex == ds[0])
