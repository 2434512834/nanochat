"""Manual, atomic stable-reference changes backed by release history."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from nanochat.runtime.checkpoint_release import authenticate_release_checkpoint
from nanochat.self_improvement.experiments import read_experiment


def update_stable(database, *, base_dir, experiment_id=None, rollback_to=None, expected_release=None):
    if (experiment_id is None) == (rollback_to is None):
        raise ValueError("specify one experiment to promote or one historical release to restore")
    decision = None
    if experiment_id is not None:
        decision = read_experiment(database, experiment_id)["decision"]
        if decision.get("passed") is not True:
            raise ValueError("experiment did not pass regression gates")
    path = Path(database).resolve(strict=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS releases ("
            "id INTEGER PRIMARY KEY, checkpoint TEXT NOT NULL, experiment_id TEXT, rollback_to INTEGER)"
        )
        active = connection.execute("SELECT id, checkpoint FROM releases ORDER BY id DESC LIMIT 1").fetchone()
        current = active[0] if active else None
        if current != expected_release:
            raise ValueError(f"stable release changed: expected {expected_release}, found {current}")
        if decision is not None:
            baseline, baseline_tokenizer = authenticate_release_checkpoint(decision["baseline_checkpoint"], base_dir)
            if active and baseline != json.loads(active[1]):
                raise ValueError("experiment baseline does not match the stable release")
            if not active:
                connection.execute("INSERT INTO releases(checkpoint) VALUES (?)", (json.dumps(baseline),))
            target = decision["candidate_checkpoint"]
        else:
            old = connection.execute("SELECT checkpoint FROM releases WHERE id = ?", (rollback_to,)).fetchone()
            if old is None or rollback_to == current:
                raise ValueError("rollback requires a different historical release")
            target = json.loads(old[0])
        target, target_tokenizer = authenticate_release_checkpoint(target, base_dir)
        if decision is not None and target_tokenizer != baseline_tokenizer:
            raise ValueError("candidate and baseline tokenizer fingerprints differ")
        cursor = connection.execute(
            "INSERT INTO releases(checkpoint, experiment_id, rollback_to) VALUES (?, ?, ?)",
            (json.dumps(target), experiment_id, rollback_to),
        )
        return {"release_id": cursor.lastrowid, "checkpoint": target}
