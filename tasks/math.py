"""MATH, MATH500 and local AIME-lite generative math evaluation tasks."""

import os
from pathlib import Path

from nanochat.verifiers import MathAnswerVerifier, extract_math_answer
from tasks.common import Task, load_hub_dataset, read_csv_rows, read_jsonl_rows


def _read_local_rows(path):
    path = Path(path)
    if path.is_dir():
        rows = []
        for child in sorted(path.iterdir()):
            if child.suffix == ".jsonl":
                rows.extend(read_jsonl_rows(child))
            elif child.suffix == ".csv":
                rows.extend(read_csv_rows(child))
        if not rows:
            raise ValueError(f"{path}: no .jsonl or .csv rows")
        return rows
    if path.suffix == ".jsonl":
        return read_jsonl_rows(path)
    if path.suffix == ".csv":
        return read_csv_rows(path)
    raise ValueError(f"unsupported local math benchmark file: {path}")


def extract_dataset_answer(row):
    for key in ("answer", "final_answer", "expected_answer"):
        if key in row and row[key] is not None:
            return extract_math_answer(str(row[key]))
    solution = str(row.get("solution", "")).strip()
    return extract_math_answer(solution)


class _MathBase(Task):
    repo_id = ""
    subset = "default"
    valid_splits = frozenset({"train", "test"})
    local_env = ""

    def __init__(self, subset=None, split="test", rows=None, local_path=None, **kwargs):
        super().__init__(**kwargs)
        subset = self.subset if subset is None else subset
        if split not in self.valid_splits:
            raise ValueError(
                f"{type(self).__name__} split must be one of {sorted(self.valid_splits)}"
            )
        local_path = local_path or (os.environ.get(self.local_env, "") if self.local_env else "")
        if rows is not None:
            self.ds = _ListDataset(rows).shuffle(seed=42)
        elif local_path:
            self.ds = _ListDataset(_read_local_rows(local_path)).shuffle(seed=42)
        elif self.repo_id:
            self.ds = load_hub_dataset(self.repo_id, subset=subset, split=split).shuffle(seed=42)
        else:
            raise ValueError(
                f"{type(self).__name__} requires rows=... or local data via {self.local_env}"
            )

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        problem = str(row.get("problem", row.get("question", row.get("prompt", "")))).strip()
        if not problem:
            raise ValueError(f"{type(self).__name__} row {index} is missing problem/question")
        solution = str(row.get("solution", row.get("answer", ""))).strip()
        expected = extract_dataset_answer(row)
        return {
            "messages": [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": solution},
            ],
            "expected_answer": expected,
        }

    def evaluate(self, problem, completion):
        verifier = MathAnswerVerifier(problem["expected_answer"], tolerance=1e-9)
        return verifier.verify(problem["messages"][0]["content"], completion).correct


class MATH(_MathBase):
    repo_id = "hendrycks/competition_math"
    subset = "default"
    valid_splits = frozenset({"train", "test"})


class MATH500(_MathBase):
    repo_id = "HuggingFaceH4/MATH-500"
    subset = "default"
    valid_splits = frozenset({"test"})


class _ListDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def shuffle(self, seed):
        import random

        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return _ListDataset(rows)

    def __getitem__(self, index):
        return self.rows[index]


class AIMELite(_MathBase):
    """A local, verifiable AIME-style gate.

    Use JSONL/CSV rows with ``problem``/``question``/``prompt`` and
    ``answer``/``final_answer``/``expected_answer``. Keeping this local avoids
    binding the gate to a moving third-party AIME dataset name.
    """

    repo_id = ""
    subset = "default"
    valid_splits = frozenset({"test"})
    local_env = "NANOCHAT_AIME_LITE_PATH"
