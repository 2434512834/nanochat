"""SQLite run records and an executor lease shared with a live child."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone


@contextmanager
def lease(directory):
    if os.name != "posix":
        raise ValueError("pipeline execution requires a POSIX host")
    import fcntl

    with (directory / "executor.lock").open("ab") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("this run still has an executor or stage process") from exc
        # Closing, rather than explicitly unlocking, lets a surviving child
        # retain the same open-file-description lock if the parent dies.
        yield handle.fileno()


def now():
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    def __init__(self, directory):
        self.path = directory / "state.sqlite"

    @contextmanager
    def connect(self):
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    def initialize(self, metadata, stage_ids):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("CREATE TABLE run (metadata TEXT NOT NULL, cancelled INTEGER NOT NULL)")
            conn.execute("CREATE TABLE stage (id TEXT PRIMARY KEY, status TEXT, attempt INTEGER, detail TEXT)")
            conn.execute("CREATE TABLE event (seq INTEGER PRIMARY KEY, stage TEXT, time TEXT, status TEXT, detail TEXT)")
            conn.execute("INSERT INTO run VALUES (?, 0)", (json.dumps(metadata),))
            conn.executemany("INSERT INTO stage VALUES (?, 'PENDING', 0, '{}')", [(key,) for key in stage_ids])

    def snapshot(self):
        with self.connect() as conn:
            conn.execute("BEGIN")
            run = conn.execute("SELECT * FROM run").fetchone()
            stages = {row["id"]: {**dict(row), "detail": json.loads(row["detail"])}
                      for row in conn.execute("SELECT * FROM stage ORDER BY rowid")}
            events = [{**dict(row), "detail": json.loads(row["detail"])}
                      for row in conn.execute("SELECT * FROM event ORDER BY seq")]
        return {**json.loads(run["metadata"]), "cancelled": bool(run["cancelled"]),
                "stages": stages, "events": events}

    def update(self, key, status, **detail):
        payload = json.dumps(detail)
        with self.connect() as conn:
            conn.execute(
                "UPDATE stage SET status=?, attempt=attempt+?, detail=? WHERE id=?",
                (status, int(status == "RUNNING"), payload, key),
            )
            conn.execute("INSERT INTO event(stage,time,status,detail) VALUES (?,?,?,?)",
                         (key, now(), status, payload))

    def cancel(self, value=True):
        with self.connect() as conn:
            conn.execute("UPDATE run SET cancelled=?", (int(value),))

    def cancelled(self):
        with self.connect() as conn:
            return bool(conn.execute("SELECT cancelled FROM run").fetchone()[0])
