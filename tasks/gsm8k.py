"""GSM8K generative math evaluation.

The task reads the local Hub parquet cache prepared by this project. It does
not download data at evaluation time.
"""

import re

from nanochat.verifiers import MathAnswerVerifier
from tasks.common import Task, load_hub_dataset

_GSM_FINAL_RE = re.compile(r"####\s*(?P<answer>.+)\s*$")


def extract_gsm8k_answer(answer):
    match = _GSM_FINAL_RE.search(str(answer).strip())
    return (match.group("answer") if match else str(answer)).strip()


class GSM8K(Task):
    def __init__(self, subset="main", split="test", **kwargs):
        super().__init__(**kwargs)
        if subset != "main":
            raise ValueError("GSM8K subset must be main")
        if split not in {"train", "test"}:
            raise ValueError("GSM8K split must be train|test")
        self.ds = load_hub_dataset("openai/gsm8k", subset=subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        question = str(row["question"]).strip()
        rationale = str(row.get("answer", "")).strip()
        final_answer = extract_gsm8k_answer(rationale)
        return {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": rationale},
            ],
            "expected_answer": final_answer,
        }

    def evaluate(self, problem, completion):
        verifier = MathAnswerVerifier(problem["expected_answer"], tolerance=1e-9)
        return verifier.verify(problem["messages"][0]["content"], completion).correct
