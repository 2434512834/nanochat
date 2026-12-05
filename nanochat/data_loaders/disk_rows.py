"""Temporary, disk-backed storage for JSON-compatible dataset rows."""

import json
import operator
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import finalize


class DiskRows(Sequence):
    def __init__(self, rows=()):
        workspace = TemporaryDirectory(prefix="nanochat-rows-")
        database = sqlite3.connect(Path(workspace.name) / "rows.sqlite", check_same_thread=False)
        self._close = finalize(self, self._cleanup, database, workspace)
        self._database = database
        self._count = 0
        try:
            database.execute("CREATE TABLE rows (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
            self.extend(rows)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _cleanup(database, workspace):
        database.close()
        workspace.cleanup()

    def close(self):
        self._close()

    def extend(self, rows):
        # Roll back the complete append if an input iterator or write fails.
        self.flush()
        with self._database:
            cursor = self._database.executemany(
                "INSERT INTO rows (payload) VALUES (?)",
                ((json.dumps(row, ensure_ascii=False, allow_nan=False),) for row in rows),
            )
        self._count += cursor.rowcount

    def append(self, row):
        self._database.execute(
            "INSERT INTO rows (payload) VALUES (?)",
            (json.dumps(row, ensure_ascii=False, allow_nan=False),),
        )
        self._count += 1

    def flush(self):
        self._database.commit()

    def freeze(self):
        self.flush()
        self._database.execute("PRAGMA query_only = ON")
        return self

    def __len__(self):
        return self._count

    def __iter__(self):
        for (payload,) in self._database.execute("SELECT payload FROM rows ORDER BY id"):
            yield json.loads(payload)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._count))]
        index = operator.index(index)
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        (payload,) = self._database.execute(
            "SELECT payload FROM rows WHERE id = ?", (index + 1,),
        ).fetchone()
        return json.loads(payload)

    def __eq__(self, other):
        if not isinstance(other, (DiskRows, list)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))
