"""University-level evaluation tasks.

These task wrappers bind benchmark rows to the existing chat evaluation
interface. They intentionally do not download data at eval time; Hugging Face
datasets must be prepared into the local task cache, while local gates can be
provided via environment variables.
"""

from __future__ import annotations

import hashlib
import os
import random
from collections.abc import Mapping
from pathlib import Path

from nanochat.execution import execute_code
from nanochat.verifiers import DEFAULT_VERIFIER_REGISTRY
from tasks.common import Task, load_hub_dataset, read_csv_rows, read_jsonl_rows, render_mc
from tasks.humaneval import extract_imports, extract_program

LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


class ListDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def shuffle(self, seed):
        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return ListDataset(rows)

    def __getitem__(self, index):
        return self.rows[index]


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
    raise ValueError(f"unsupported local benchmark file: {path}")


def _first_present(row, *keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    lowered = {str(key).casefold(): value for key, value in row.items()}
    for key in keys:
        value = lowered.get(str(key).casefold())
        if value is not None:
            return value
    return None


def _normalize_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


def _normalize_answer(raw, letters):
    if isinstance(raw, bool):
        raise ValueError("answer must not be boolean")
    if isinstance(raw, int):
        if 0 <= raw < len(letters):
            return letters[raw]
        raise ValueError(f"answer index {raw} is outside choices")
    if isinstance(raw, str):
        text = raw.strip()
        upper = text.upper()
        if upper in letters:
            return upper
    raise ValueError(f"answer must be a letter or index, got {raw!r}")


def _list_choices(raw):
    if isinstance(raw, list):
        return [str(choice).strip() for choice in raw if str(choice).strip()]
    if isinstance(raw, tuple):
        return [str(choice).strip() for choice in raw if str(choice).strip()]
    return []


def _choice_columns(row):
    choices = _list_choices(_first_present(row, "choices", "options", "candidates"))
    if choices:
        return choices
    choices = []
    for letter in LETTERS:
        value = _first_present(row, letter, letter.lower(), f"choice_{letter}", f"option_{letter}")
        if value is not None and str(value).strip():
            choices.append(str(value).strip())
        elif choices:
            break
    return choices


def _stable_shuffle(items, key):
    rows = list(items)
    seed = int.from_bytes(
        hashlib.blake2b(str(key).encode("utf-8"), digest_size=8).digest(), "little"
    )
    random.Random(seed).shuffle(rows)
    return rows


def _normalize_mc_row(row, *, source, allow_answer_text=False):
    if not isinstance(row, Mapping):
        raise ValueError(f"{source}: row must be an object")
    question = _normalize_text(
        _first_present(
            row, "question", "Question", "prompt", "input", "problem", "problem_statement"
        ),
        f"{source}: question",
    )
    choices = _choice_columns(row)
    answer = _first_present(
        row, "answer", "Answer", "label", "target", "answer_index", "correct_answer"
    )
    if allow_answer_text and not choices:
        correct = _first_present(row, "Correct Answer", "correct", "correct_answer")
        incorrect = [
            _first_present(
                row, f"Incorrect Answer {index}", f"incorrect_{index}", f"incorrect_answer_{index}"
            )
            for index in range(1, 4)
        ]
        if correct is not None and all(value is not None for value in incorrect):
            choices = _stable_shuffle(
                [str(correct), *(str(value) for value in incorrect)], question
            )
            answer = choices.index(str(correct))
    if len(choices) < 2:
        raise ValueError(f"{source}: multiple-choice row needs at least two choices")
    letters = LETTERS[: len(choices)]
    if allow_answer_text and isinstance(answer, str) and answer.strip().upper() not in letters:
        normalized = answer.strip()
        try:
            answer = choices.index(normalized)
        except ValueError as exc:
            raise ValueError(f"{source}: answer text is not in choices") from exc
    answer_letter = _normalize_answer(answer, letters)
    return question, choices, answer_letter, letters


class FlexibleMultipleChoiceTask(Task):
    repo_id = ""
    subset = "default"
    split = "test"
    local_env = ""
    benchmark_name = ""
    allow_answer_text = False

    def __init__(self, subset=None, split=None, rows=None, local_path=None, **kwargs):
        super().__init__(**kwargs)
        self.subset = self.subset if subset is None else subset
        self.split = self.split if split is None else split
        self.benchmark_name = self.benchmark_name or type(self).__name__
        local_path = local_path or (os.environ.get(self.local_env, "") if self.local_env else "")
        if rows is not None:
            self.ds = ListDataset(rows).shuffle(seed=42)
        elif local_path:
            self.ds = ListDataset(_read_local_rows(local_path)).shuffle(seed=42)
        else:
            self.ds = load_hub_dataset(self.repo_id, self.subset, split=self.split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "categorical"

    def num_examples(self):
        return len(self.ds)

    def _example_from_row(self, row, index):
        question, choices, answer, letters = _normalize_mc_row(
            row,
            source=f"{self.benchmark_name}:{index}",
            allow_answer_text=self.allow_answer_text,
        )
        return {
            "messages": [
                {"role": "user", "content": render_mc(question, letters, choices)},
                {"role": "assistant", "content": answer},
            ],
            "letters": letters,
            "benchmark": self.benchmark_name,
            "category": _first_present(row, "category", "subject", "domain") or "",
        }

    def get_example(self, index):
        return self._example_from_row(self.ds[index], index)

    def evaluate(self, problem, completion):
        return completion in problem["letters"] and completion == problem["messages"][-1]["content"]


class VerifierGenerativeTask(Task):
    repo_id = ""
    subset = "default"
    split = "test"
    local_env = ""
    benchmark_name = ""

    def __init__(self, subset=None, split=None, rows=None, local_path=None, **kwargs):
        super().__init__(**kwargs)
        self.subset = self.subset if subset is None else subset
        self.split = self.split if split is None else split
        self.benchmark_name = self.benchmark_name or type(self).__name__
        local_path = local_path or (os.environ.get(self.local_env, "") if self.local_env else "")
        if rows is not None:
            self.ds = ListDataset(rows).shuffle(seed=42)
        elif local_path:
            self.ds = ListDataset(_read_local_rows(local_path)).shuffle(seed=42)
        else:
            self.ds = load_hub_dataset(self.repo_id, self.subset, split=self.split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.ds)

    def _target(self, row, *, required=True):
        target = _first_present(
            row, "target", "answer", "answers", "label", "reference", "canonical_solution"
        )
        if target is None and not required:
            return ""
        if isinstance(target, list):
            return [str(item).strip() for item in target if str(item).strip()]
        return _normalize_text(target, "target")

    def _verifier(self, row):
        verifier = row.get("verifier")
        if isinstance(verifier, Mapping):
            return dict(verifier)
        required = row.get("required_text")
        if isinstance(required, list):
            return {"type": "contains", "contains": [str(value) for value in required]}
        target = self._target(row)
        if isinstance(target, list):
            return {"type": "contains", "contains": target[:1]}
        return {"type": "exact", "expected": target}

    def get_example(self, index):
        row = self.ds[index]
        prompt = _normalize_text(
            _first_present(row, "prompt", "input", "question", "problem", "instruction"),
            f"{self.benchmark_name}:{index}: prompt",
        )
        has_explicit_verifier = isinstance(row.get("verifier"), Mapping) or isinstance(
            row.get("required_text"), list
        )
        target = self._target(row, required=not has_explicit_verifier)
        assistant_target = target[0] if isinstance(target, list) else target
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": assistant_target},
            ],
            "verifier": self._verifier(row),
            "benchmark": self.benchmark_name,
        }

    def evaluate(self, problem, completion):
        binding = DEFAULT_VERIFIER_REGISTRY.build(problem["verifier"])
        return binding.verify(problem["messages"][0]["content"], completion).correct


class MMLUPro(FlexibleMultipleChoiceTask):
    repo_id = "TIGER-Lab/MMLU-Pro"
    subset = "default"
    split = "test"
    local_env = "NANOCHAT_MMLU_PRO_PATH"
    benchmark_name = "MMLU-Pro"
    allow_answer_text = True


class GPQA(FlexibleMultipleChoiceTask):
    repo_id = "Idavidrein/gpqa"
    subset = "gpqa_diamond"
    split = "train"
    local_env = "NANOCHAT_GPQA_PATH"
    benchmark_name = "GPQA"
    allow_answer_text = True


class TruthfulQA(FlexibleMultipleChoiceTask):
    repo_id = "truthfulqa/truthful_qa"
    subset = "multiple_choice"
    split = "validation"
    local_env = "NANOCHAT_TRUTHFULQA_PATH"
    benchmark_name = "TruthfulQA"

    def get_example(self, index):
        row = self.ds[index]
        if isinstance(row.get("mc1_targets"), Mapping):
            choices = row["mc1_targets"].get("choices")
            labels = row["mc1_targets"].get("labels")
            if isinstance(choices, list) and isinstance(labels, list) and 1 in labels:
                row = {
                    **row,
                    "choices": choices,
                    "answer": labels.index(1),
                }
        return self._example_from_row(row, index)


class BBH(VerifierGenerativeTask):
    repo_id = "lukaemon/bbh"
    subset = "default"
    split = "test"
    local_env = "NANOCHAT_BBH_PATH"
    benchmark_name = "BBH"


class BigBenchLite(VerifierGenerativeTask):
    repo_id = "tasksource/bigbench"
    subset = "default"
    split = "test"
    local_env = "NANOCHAT_BIGBENCH_LITE_PATH"
    benchmark_name = "Big-Bench-Lite"


class IFEval(VerifierGenerativeTask):
    repo_id = "google/IFEval"
    subset = "default"
    split = "train"
    local_env = "NANOCHAT_IFEVAL_PATH"
    benchmark_name = "IFEval"

    _OFFICIAL_FIELDS = frozenset({"key", "instruction_id_list", "prompt", "kwargs"})

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        modes = {self._row_mode(self.ds[index], index) for index in range(len(self.ds))}
        if len(modes) > 1:
            raise ValueError(
                "IFEval cannot mix official instruction_id_list/kwargs rows with "
                "legacy explicit-verifier smoke rows"
            )
        self.evaluation_mode = next(iter(modes), "official_strict")

    def _row_mode(self, row, index):
        if not isinstance(row, Mapping):
            raise ValueError(f"IFEval:{index}: row must be an object")
        if any(field in row for field in self._OFFICIAL_FIELDS - {"prompt"}):
            self._official_input(row, index)
            return "official_strict"
        if isinstance(row.get("verifier"), Mapping) or isinstance(row.get("required_text"), list):
            return "legacy_explicit_verifier_smoke"
        raise ValueError(
            f"IFEval:{index}: expected official key/instruction_id_list/prompt/kwargs "
            "fields or an explicit verifier smoke row"
        )

    @staticmethod
    def _official_input(row, index):
        key = row.get("key")
        if isinstance(key, bool) or not isinstance(key, int):
            raise ValueError(f"IFEval:{index}: key must be an integer")
        prompt = _normalize_text(row.get("prompt"), f"IFEval:{index}: prompt")
        instruction_ids = row.get("instruction_id_list")
        kwargs_list = row.get("kwargs")
        if (
            not isinstance(instruction_ids, (list, tuple))
            or not instruction_ids
            or any(not isinstance(value, str) or not value.strip() for value in instruction_ids)
        ):
            raise ValueError(
                f"IFEval:{index}: instruction_id_list must contain non-empty instruction IDs"
            )
        normalized_ids = [value.strip() for value in instruction_ids]
        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError(f"IFEval:{index}: instruction_id_list contains duplicates")
        if not isinstance(kwargs_list, (list, tuple)) or len(kwargs_list) != len(normalized_ids):
            raise ValueError(f"IFEval:{index}: kwargs must contain one object per instruction ID")
        normalized_kwargs = []
        for kwargs_index, instruction_kwargs in enumerate(kwargs_list):
            if not isinstance(instruction_kwargs, Mapping):
                raise ValueError(f"IFEval:{index}: kwargs[{kwargs_index}] must be an object")
            normalized_kwargs.append(dict(instruction_kwargs))
        return {
            "key": key,
            "instruction_id_list": normalized_ids,
            "prompt": prompt,
            "kwargs": normalized_kwargs,
        }

    @property
    def quality_gate_eligible(self):
        return self.evaluation_mode == "official_strict"

    @property
    def metric_semantics(self):
        if self.evaluation_mode == "official_strict":
            return "official_ifeval_strict_prompt_level_all_instructions"
        return "explicit_verifier_smoke_only_not_official_ifeval"

    def result_metric_name(self, num_samples):
        if self.evaluation_mode == "official_strict":
            return (
                "strict_prompt_accuracy"
                if num_samples == 1
                else f"strict_prompt_pass@{num_samples}"
            )
        return (
            "verifier_smoke_accuracy" if num_samples == 1 else f"verifier_smoke_pass@{num_samples}"
        )

    def get_example(self, index):
        row = self.ds[index]
        mode = self._row_mode(row, index)
        if mode != "official_strict":
            problem = super().get_example(index)
            problem["evaluation_mode"] = mode
            return problem
        official_input = self._official_input(row, index)
        return {
            "messages": [
                {"role": "user", "content": official_input["prompt"]},
                {"role": "assistant", "content": ""},
            ],
            "ifeval_input": official_input,
            "benchmark": self.benchmark_name,
            "evaluation_mode": mode,
        }

    def evaluate(self, problem, completion):
        if problem.get("evaluation_mode") != "official_strict":
            return super().evaluate(problem, completion)
        try:
            from instruction_following_eval import evaluation_lib
        except ImportError as exc:
            raise RuntimeError(
                "official IFEval scoring requires google-research/"
                "instruction_following_eval on PYTHONPATH; refusing to substitute "
                "generic target/verifier scoring"
            ) from exc
        official_input = problem["ifeval_input"]
        input_example = evaluation_lib.InputExample(**official_input)
        output = evaluation_lib.test_instruction_following_strict(
            input_example,
            {official_input["prompt"]: completion},
        )
        return bool(output.follow_all_instructions)


class MBPP(Task):
    repo_id = "google-research-datasets/mbpp"
    subset = "sanitized"
    split = "test"
    local_env = "NANOCHAT_MBPP_PATH"

    def __init__(self, subset=None, split=None, rows=None, local_path=None, **kwargs):
        super().__init__(**kwargs)
        self.subset = self.subset if subset is None else subset
        self.split = self.split if split is None else split
        local_path = local_path or os.environ.get(self.local_env, "")
        if rows is not None:
            self.ds = ListDataset(rows).shuffle(seed=42)
        elif local_path:
            self.ds = ListDataset(_read_local_rows(local_path)).shuffle(seed=42)
        else:
            self.ds = load_hub_dataset(self.repo_id, self.subset, split=self.split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        prompt = _normalize_text(
            _first_present(row, "text", "prompt", "question"), f"MBPP:{index}: prompt"
        )
        code = str(_first_present(row, "code", "canonical_solution", "solution") or "")
        tests = _first_present(row, "test_list", "tests", "test")
        if isinstance(tests, list):
            test_code = "\n".join(str(item) for item in tests)
        else:
            test_code = _normalize_text(tests, f"MBPP:{index}: tests")
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": code},
            ],
            "test": test_code,
        }

    def evaluate(self, problem, completion):
        imports = extract_imports(problem["messages"][0]["content"])
        program = imports + "\n\n" + extract_program(completion) + "\n\n" + problem["test"]
        return execute_code(program).success


class SWEbenchPatchGate(VerifierGenerativeTask):
    local_env = ""
    benchmark_name = "SWE-bench"
    quality_gate_eligible = False
    metric_semantics = "unified_diff_or_explicit_verifier_smoke_only_not_swebench_test_resolution"

    def result_metric_name(self, num_samples):
        return "patch_shape_smoke" if num_samples == 1 else f"patch_shape_smoke_pass@{num_samples}"

    def _verifier(self, row):
        verifier = row.get("verifier")
        if isinstance(verifier, Mapping):
            return dict(verifier)
        expected_patch = _first_present(row, "patch", "gold_patch", "expected_patch")
        if isinstance(expected_patch, str) and expected_patch.strip():
            return {"type": "contains", "contains": [expected_patch.strip()]}
        return {
            "type": "regex",
            "pattern": r"(?m)^(diff --git|--- a/|\+\+\+ b/)",
        }

    def get_example(self, index):
        row = self.ds[index]
        prompt = _normalize_text(
            _first_present(row, "problem_statement", "prompt", "question", "issue"),
            f"{self.benchmark_name}:{index}: prompt",
        )
        target = str(_first_present(row, "patch", "gold_patch", "expected_patch") or "")
        return {
            "messages": [
                {
                    "role": "user",
                    "content": "Return a minimal unified diff patch for this issue:\n" + prompt,
                },
                {"role": "assistant", "content": target},
            ],
            "verifier": self._verifier(row),
            "benchmark": self.benchmark_name,
        }


class SWEbenchLite(SWEbenchPatchGate):
    repo_id = "princeton-nlp/SWE-bench_Lite"
    subset = "default"
    split = "test"
    local_env = "NANOCHAT_SWEBENCH_LITE_PATH"
    benchmark_name = "SWE-bench-Lite"


class SWEbenchVerified(SWEbenchPatchGate):
    repo_id = "princeton-nlp/SWE-bench_Verified"
    subset = "default"
    split = "test"
    local_env = "NANOCHAT_SWEBENCH_VERIFIED_PATH"
    benchmark_name = "SWE-bench-Verified"


class ChineseUniversity(FlexibleMultipleChoiceTask):
    repo_id = "nanochat/chinese_university_gate"
    subset = "default"
    split = "test"
    local_env = "NANOCHAT_CHINESE_UNIVERSITY_PATH"
    benchmark_name = "Chinese-University"
    allow_answer_text = True
