"""
Chinese multiple-choice evaluation tasks.

The loaders support Hugging Face parquet exports through tasks.common, and also
local CSV/JSONL mirrors through NANOCHAT_CEVAL_DIR / NANOCHAT_CMMLU_DIR. Local
mirrors are useful for offline eval and for keeping benchmark data outside the
repo.
"""

import os
import random
from pathlib import Path

from tasks.common import Task, load_hub_dataset, read_csv_rows, read_jsonl_rows

LETTERS = ("A", "B", "C", "D")

CEVAL_SUBJECTS = (
    "computer_network",
    "operating_system",
    "computer_architecture",
    "college_programming",
    "college_physics",
    "college_chemistry",
    "advanced_mathematics",
    "probability_and_statistics",
    "discrete_mathematics",
    "electrical_engineer",
    "metrology_engineer",
    "high_school_mathematics",
    "high_school_physics",
    "high_school_chemistry",
    "high_school_biology",
    "middle_school_mathematics",
    "middle_school_biology",
    "middle_school_physics",
    "middle_school_chemistry",
    "veterinary_medicine",
    "college_economics",
    "business_administration",
    "marxism",
    "mao_zedong_thought",
    "education_science",
    "teacher_qualification",
    "high_school_politics",
    "high_school_geography",
    "middle_school_politics",
    "middle_school_geography",
    "modern_chinese_history",
    "ideological_and_moral_cultivation",
    "logic",
    "law",
    "chinese_language_and_literature",
    "art_studies",
    "professional_tour_guide",
    "legal_professional",
    "high_school_chinese",
    "high_school_history",
    "middle_school_history",
    "civil_servant",
    "sports_science",
    "plant_protection",
    "basic_medicine",
    "clinical_medicine",
    "urban_and_rural_planner",
    "accountant",
    "fire_engineer",
    "environmental_impact_assessment_engineer",
    "tax_accountant",
    "physician",
)

CEVAL_HARD_SUBJECTS = (
    "advanced_mathematics",
    "discrete_mathematics",
    "probability_and_statistics",
    "college_chemistry",
    "college_physics",
    "high_school_mathematics",
    "high_school_chemistry",
    "high_school_physics",
)

CMMLU_SUBJECTS = (
    "agronomy",
    "anatomy",
    "ancient_chinese",
    "arts",
    "astronomy",
    "business_ethics",
    "chinese_civil_service_exam",
    "chinese_driving_rule",
    "chinese_food_culture",
    "chinese_foreign_policy",
    "chinese_history",
    "chinese_literature",
    "chinese_teacher_qualification",
    "clinical_knowledge",
    "college_actuarial_science",
    "college_education",
    "college_engineering_hydrology",
    "college_law",
    "college_mathematics",
    "college_medical_statistics",
    "college_medicine",
    "computer_science",
    "computer_security",
    "conceptual_physics",
    "construction_project_management",
    "economics",
    "education",
    "electrical_engineering",
    "elementary_chinese",
    "elementary_commonsense",
    "elementary_information_and_technology",
    "elementary_mathematics",
    "ethology",
    "food_science",
    "genetics",
    "global_facts",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_geography",
    "high_school_mathematics",
    "high_school_physics",
    "high_school_politics",
    "human_sexuality",
    "international_law",
    "journalism",
    "jurisprudence",
    "legal_and_moral_basis",
    "logical",
    "machine_learning",
    "management",
    "marketing",
    "marxist_theory",
    "modern_chinese",
    "nutrition",
    "philosophy",
    "professional_accounting",
    "professional_law",
    "professional_medicine",
    "professional_psychology",
    "public_relations",
    "security_study",
    "sociology",
    "sports_science",
    "traditional_chinese_medicine",
    "virology",
    "world_history",
    "world_religions",
)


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


def render_zh_mc(question, letters, choices, subject=None):
    subject_text = f"关于{subject}的" if subject else ""
    query = f"以下是{subject_text}单项选择题，请选出正确答案。\n"
    query += f"{question}\n"
    query += "".join(
        f"{letter}. {choice}\n" for letter, choice in zip(letters, choices, strict=False)
    )
    query += "\n只回答正确选项的字母。"
    return query


def _first_present(row, *keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    lowered = {str(key).lower(): value for key, value in row.items()}
    for key in keys:
        value = lowered.get(str(key).lower())
        if value is not None:
            return value
    return None


def _normalize_answer(raw):
    if isinstance(raw, bool):
        raise ValueError(f"answer must not be boolean, got {raw!r}")
    if isinstance(raw, int):
        if 0 <= raw < len(LETTERS):
            return LETTERS[raw]
        raise ValueError(f"answer index must be 0..3, got {raw}")
    if isinstance(raw, str):
        text = raw.strip().upper()
        if text in LETTERS:
            return text
    raise ValueError(f"answer must be one of {LETTERS}, got {raw!r}")


def normalize_mc_row(row, subject):
    question = _first_present(row, "question", "Question", "prompt", "input")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{subject}: row is missing a non-empty question")
    choices = []
    for letter in LETTERS:
        choice = _first_present(
            row, letter, letter.lower(), f"choice_{letter}", f"choice_{letter.lower()}"
        )
        if not isinstance(choice, str) or not choice.strip():
            raise ValueError(f"{subject}: row is missing choice {letter}")
        choices.append(choice)
    answer = _normalize_answer(_first_present(row, "answer", "Answer", "label", "target"))
    return question.strip(), choices, answer


def _local_candidates(local_dir, subject, split):
    root = Path(local_dir)
    stems = [
        root / split / f"{subject}_{split}",
        root / split / subject,
        root / subject / split,
        root / f"{subject}_{split}",
        root / subject,
    ]
    for stem in stems:
        yield stem.with_suffix(".csv")
        yield stem.with_suffix(".jsonl")


def load_local_dataset(local_dir, subject, split):
    for path in _local_candidates(local_dir, subject, split):
        if path.exists():
            rows = read_csv_rows(path) if path.suffix == ".csv" else read_jsonl_rows(path)
            return ListDataset(rows)
    checked = ", ".join(str(path) for path in _local_candidates(local_dir, subject, split))
    raise FileNotFoundError(
        f"No local benchmark file found for {subject}/{split}; checked: {checked}"
    )


class ChineseMCTask(Task):
    repo_id = ""
    local_env = ""
    all_subjects = ()
    hard_subjects = ()
    benchmark_name = "ChineseMC"

    def __init__(self, subset="all", split="test", rows=None, local_dir=None, **kwargs):
        super().__init__(**kwargs)
        self.subset = subset
        self.split = split
        self.subjects = self.resolve_subjects(subset)
        self.rows = []
        if rows is not None:
            if len(self.subjects) != 1:
                raise ValueError("test rows can only be injected for a single subject subset")
            self.rows = [(self.subjects[0], row) for row in rows]
        else:
            for subject in self.subjects:
                ds = self.load_subject(subject, split, local_dir=local_dir)
                ds = ds.shuffle(seed=42)
                self.rows.extend((subject, ds[i]) for i in range(len(ds)))
            # A global deterministic shuffle prevents --max-problems from
            # selecting only the first subjects in the fixed subject list.
            random.Random(42).shuffle(self.rows)
        if not self.rows:
            raise ValueError(f"{self.benchmark_name} {subset}/{split} produced no rows")

    def resolve_subjects(self, subset):
        if subset == "all":
            return tuple(self.all_subjects)
        if subset == "hard":
            if not self.hard_subjects:
                raise ValueError(f"{self.benchmark_name} has no hard subset")
            return tuple(self.hard_subjects)
        return (subset,)

    def load_subject(self, subject, split, local_dir=None):
        local_dir = local_dir or os.environ.get(self.local_env, "")
        if local_dir:
            return load_local_dataset(local_dir, subject, split)
        return load_hub_dataset(self.repo_id, subject, split=split)

    @property
    def eval_type(self):
        return "categorical"

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        subject, row = self.rows[index]
        question, choices, answer = normalize_mc_row(row, subject)
        user_message = render_zh_mc(question, LETTERS, choices, subject=subject)
        return {
            "messages": [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": answer},
            ],
            "letters": LETTERS,
            "subject": subject,
            "benchmark": self.benchmark_name,
        }

    def evaluate(self, problem, completion):
        if completion not in LETTERS:
            return False
        return completion == problem["messages"][-1]["content"]


class CEval(ChineseMCTask):
    repo_id = "ceval/ceval-exam"
    local_env = "NANOCHAT_CEVAL_DIR"
    all_subjects = CEVAL_SUBJECTS
    hard_subjects = CEVAL_HARD_SUBJECTS
    benchmark_name = "C-Eval"

    def __init__(self, subset="all", split="val", **kwargs):
        if split not in {"dev", "val", "test"}:
            raise ValueError("C-Eval split must be dev|val|test")
        super().__init__(subset=subset, split=split, **kwargs)


class CMMLU(ChineseMCTask):
    repo_id = "haonan-li/cmmlu"
    local_env = "NANOCHAT_CMMLU_DIR"
    all_subjects = CMMLU_SUBJECTS
    benchmark_name = "CMMLU"

    def __init__(self, subset="all", split="test", **kwargs):
        if split not in {"dev", "test"}:
            raise ValueError("CMMLU split must be dev|test")
        super().__init__(subset=subset, split=split, **kwargs)
