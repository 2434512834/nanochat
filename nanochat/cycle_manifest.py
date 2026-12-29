"""Durable stage commits for a cycle already holding its lifecycle lock."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

from eval.fixed_scoring import sha256_file
from nanochat.checkpoint_manager import _sync_directory
from nanochat.training_routes.admission import parse_training_row


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


class CycleManifest:
    def __init__(self, root, plan, publish):
        self.root = root.resolve()
        self.path = root / "run_manifest.json"
        self.publish = publish
        self.binding = sha256_file(plan)
        if self.path.exists():
            self.state = parse_training_row(self.path.read_bytes())
            if (self.state.get("kind"), self.state.get("schema_version"), self.state.get("plan_sha256")) != (
                "training_cycle", 1, self.binding,
            ):
                raise ValueError("Cycle run manifest kind, version or frozen plan changed")
            if UUID(self.state["run_id"]).hex != self.state["run_id"]:
                raise ValueError("Invalid cycle run ID")
        else:
            prior = root / "training_status.json"
            owner = parse_training_row(prior.read_bytes()).get("run_id") if prior.is_file() else None
            self.state = dict(kind="training_cycle", schema_version=1,
                              run_id=UUID(owner or os.environ.get("NANOCHAT_RUN_ID") or uuid4().hex).hex,
                              plan_sha256=self.binding, status="pending", stages={}, attempts=[])

    def save(self):
        self.publish(self.path, self.state)

    @contextmanager
    def attempt(self, *, existing_plan):
        stages = self.state["stages"]
        for stage in stages.values():
            if stage["status"] == "running":
                stage["status"] = "interrupted"
            if stage.get("evaluation", {}).get("status") == "running":
                stage["evaluation"]["status"] = "interrupted"
        attempts = self.state["attempts"]
        if attempts and attempts[-1]["status"] == "running":
            attempts[-1]["status"] = "interrupted"
        attempt = dict(attempt_id=uuid4().hex, mode="resume" if existing_plan else "fresh", status="running")
        attempts.append(attempt)
        self.state.update(status="running", attempt_id=attempt["attempt_id"], mode=attempt["mode"])
        self.save()
        prior = os.environ.get("NANOCHAT_RUN_ID")
        os.environ["NANOCHAT_RUN_ID"] = self.state["run_id"]
        try:
            yield
            attempt["status"] = self.state["status"] = "completed"
            self.save()
        except BaseException as error:
            code = getattr(error, "returncode", getattr(error, "code", None))
            status = "interrupted" if isinstance(error, KeyboardInterrupt) or code in (-15, -2, 130, 143) else "failed"
            for stage in stages.values():
                if stage["status"] == "running":
                    stage["status"] = status
                if stage.get("evaluation", {}).get("status") == "running":
                    stage["evaluation"]["status"] = status
            attempt.update(status=status, error=f"{type(error).__name__}: {str(error)[:1024]}")
            self.state["status"] = status
            self.save()
            raise
        finally:
            if prior is None:
                os.environ.pop("NANOCHAT_RUN_ID", None)
            else:
                os.environ["NANOCHAT_RUN_ID"] = prior

    def register(self, stages):
        for index, stage in enumerate(stages):
            key = str(index)
            pending = dict(mode=stage["mode"], status="pending")
            if index:
                pending["evaluation"] = {"status": "pending"}
            row = self.state["stages"].setdefault(key, pending)
            if row["mode"] != stage["mode"]:
                raise ValueError(f"Cycle stage {key} changed")
        self.save()

    def start(self, key, mode, inputs):
        key = str(key)
        row = self.state["stages"].get(key, {})
        if row.get("status") in ("running", "completed", "skipped") or row.get("mode", mode) != mode:
            raise ValueError(f"Invalid start transition for cycle stage {key}")
        fingerprint = digest(inputs)
        if row.get("inputs_sha256", fingerprint) != fingerprint:
            raise ValueError(f"Cycle stage {key} inputs changed")
        self.state["stages"][key] = dict(mode=mode, status="running", inputs_sha256=fingerprint,
                                         attempt_id=self.state["attempt_id"], **(
                                             {"parent": inputs["parent"]} if "parent" in inputs else {}
                                         ))
        if key.isdecimal() and key != "0":
            self.state["stages"][key]["evaluation"] = {"status": "pending"}
        self.save()

    def evaluating(self, key, checkpoint):
        row = self.state["stages"][str(key)]
        if row["status"] != "running" or row.get("evaluation", {}).get("status") == "running":
            raise ValueError(f"Invalid evaluation transition for cycle stage {key}")
        row.update(checkpoint=checkpoint, evaluation={"status": "running"})
        self.save()

    def finish(self, paths):
        self.state["outputs"] = self.artifacts(paths)
        self.save()

    def verify_outputs(self, *, include_stages=False):
        if include_stages:
            for row in self.state["stages"].values():
                if row["status"] in ("completed", "skipped"):
                    self.verify_artifacts(row["artifacts"])
        self.verify_artifacts(self.state.get("outputs", []))

    def artifacts(self, paths):
        artifacts = []
        directories = set()
        for path in dict.fromkeys(paths):
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            directories.add(path.parent)
            artifacts.append({"path": str(path.relative_to(self.root)), "sha256": sha256_file(path)})
        for directory in directories:
            _sync_directory(directory)
        return artifacts

    def verify_artifacts(self, records):
        for record in records:
            path = self.root / record["path"]
            if (not path.resolve().is_relative_to(self.root) or not path.is_file()
                    or sha256_file(path) != record["sha256"]):
                raise ValueError(f"Committed cycle artifact changed: {path}")

    def commit(self, key, *, artifacts=(), status="completed", **fields):
        row = self.state["stages"][str(key)]
        if row["status"] != "running" or status not in ("completed", "skipped"):
            raise ValueError(f"Invalid commit transition for cycle stage {key}")
        if str(key).isdecimal() and str(key) != "0" and status == "completed" and (
                fields.get("evaluation") != {"status": "completed", "passed": True} or not fields.get("checkpoint")):
            raise ValueError(f"Cycle stage {key} needs a checkpoint and completed passing evaluation")
        if status == "skipped" and "evaluation" in row and "evaluation" not in fields:
            fields["evaluation"] = {"status": "skipped"}
        row.update(status=status, artifacts=self.artifacts(artifacts), **fields)
        self.save()

    def committed(self, key, inputs):
        row = self.state["stages"].get(str(key))
        if row is None or row["status"] not in ("completed", "skipped"):
            return None
        if digest(inputs) != row["inputs_sha256"]:
            raise ValueError(f"Committed cycle stage {key} inputs changed")
        self.verify_artifacts(row["artifacts"])
        return row
