"""Dataset adapter for local supervised fine-tuning conversations."""

from data.sft.records import iter_records
from nanochat.data_loaders.disk_rows import DiskRows
from nanochat.post_training.sft_records import normalize_record
from nanochat.data_quality.text_cleaning import DEFAULT_SFT_TEXT_PROFILE, validate_text_profile
from tasks.common import Task


class LocalSFT(Task):
    def __init__(
        self, path, fmt="auto", start=0, stop=None, step=1, text_profile=DEFAULT_SFT_TEXT_PROFILE
    ):
        super().__init__(start=start, stop=stop, step=step)
        self.path = path
        self.fmt = fmt
        self.text_profile = validate_text_profile(text_profile)
        self.rows = DiskRows(
            normalize_record(row, fmt=fmt, source=source, text_profile=self.text_profile)
            for source, row in iter_records(path)
        ).freeze()
        if not self.rows:
            self.rows.close()
            raise ValueError(f"No valid SFT conversations found in {path}")

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        return self.rows[index]

    def evaluate(self, problem, completion):
        raise NotImplementedError(
            "LocalSFT is a training/eval-data adapter, not a scored benchmark"
        )
