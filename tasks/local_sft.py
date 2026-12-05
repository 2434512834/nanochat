"""Dataset adapter for local supervised fine-tuning conversations."""

import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import finalize

from data.sft.records import iter_records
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
        work = TemporaryDirectory(prefix="nanochat-local-sft-")
        database = sqlite3.connect(Path(work.name) / "records.sqlite", check_same_thread=False)
        self._cleanup = finalize(self, self._close_database, database, work)
        try:
            database.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, record TEXT NOT NULL)")
            database.executemany(
                "INSERT INTO records (record) VALUES (?)",
                (
                    (json.dumps(normalize_record(
                        row, fmt=fmt, source=source, text_profile=self.text_profile,
                    ), ensure_ascii=False, allow_nan=False),)
                    for source, row in iter_records(path)
                ),
            )
            self._count = database.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            if not self._count:
                raise ValueError(f"No valid SFT conversations found in {path}")
            database.commit()
            database.execute("PRAGMA query_only = ON")
        except BaseException:
            self._cleanup()
            raise
        self._database = database

    @staticmethod
    def _close_database(database, work):
        database.close()
        work.cleanup()

    @property
    def rows(self):
        """Materialize rows for callers that explicitly request the full dataset."""
        return [
            json.loads(record)
            for (record,) in self._database.execute("SELECT record FROM records ORDER BY id")
        ]

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return self._count

    def get_example(self, index):
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        record = self._database.execute(
            "SELECT record FROM records WHERE id = ?", (index + 1,),
        ).fetchone()[0]
        return json.loads(record)

    def evaluate(self, problem, completion):
        raise NotImplementedError(
            "LocalSFT is a training/eval-data adapter, not a scored benchmark"
        )
