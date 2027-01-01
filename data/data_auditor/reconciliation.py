"""Compare audit and conversion coverage without storing corpus text."""

import json
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from data.corpus_config import load_corpus_config
from data.dataset_reader import iter_records
from data.parquet.convert_to_parquet import iter_dataset_sources
from data.parquet.quality import raw_hash, sha256_file, verify_manifest


def _digest(text, turns=None):
    return raw_hash(["turns", list(turns)] if turns is not None else ["text", text])


class _Reconciliation:
    def __init__(self, db, protected, *, verify_artifacts):
        self.db = db
        self.protected = protected
        self.verify_artifacts = verify_artifacts
        self.counts = Counter()
        db.executescript("""
            CREATE TABLE files (path TEXT PRIMARY KEY, sha256 TEXT);
            CREATE TABLE coverage (side TEXT, dataset TEXT, path TEXT,
                                   PRIMARY KEY (side,dataset,path));
            CREATE TABLE expected (dataset TEXT, path TEXT, pos INTEGER, split TEXT, digest TEXT,
                                   text_digest TEXT, artifact TEXT, PRIMARY KEY (dataset,path,pos));
            CREATE TABLE audited (dataset TEXT, path TEXT, pos INTEGER, split TEXT, digest TEXT,
                                  PRIMARY KEY (dataset,path,pos));
        """)

    def _file(self, path):
        path = Path(path).resolve()
        if any(path == p or p.is_dir() and path.is_relative_to(p) for p in self.protected):
            raise ValueError("Audit output and reconciliation input overlap")
        name = str(path)
        if not self.db.execute("SELECT 1 FROM files WHERE path=?", (name,)).fetchone():
            self.db.execute("INSERT INTO files VALUES (?,?)", (name, sha256_file(path)))
        return name

    def load_plan(self, config, root):
        for name, split, path, options in iter_dataset_sources(config, root):
            path = self._file(path)
            self.db.execute("INSERT INTO coverage VALUES ('conversion',?,?)", (name, path))
            for record in iter_records(path, options):
                digest = None if record.error else _digest(record.text, record.turns)
                if record.error:
                    self.counts["conversion_read_errors"] += 1
                if record.position is not None:
                    self.db.execute("INSERT INTO expected VALUES (?,?,?,?,?,?,NULL)",
                                    (name, path, record.position, split, digest,
                                     raw_hash(record.text) if not record.error else None))

    def observe_file(self, source, path):
        dataset = source.get("conversion_dataset", source["source_id"])
        self.db.execute("INSERT OR IGNORE INTO coverage VALUES ('audit',?,?)", (dataset, self._file(path)))

    def observe_record(self, source, record, sample):
        dataset = source.get("conversion_dataset", source["source_id"])
        path = str(Path(record.source_file).resolve())
        if sample is None:
            self.counts["audit_unreadable_or_unmapped"] += 1
        if record.source_record is None:
            return
        digest = None
        if sample is not None:
            texts = [message.text for message in sample.messages]
            layout = sample.metadata["layout"]
            if all(isinstance(text, str) for text in texts):
                if layout == "dialogue_turns":
                    digest = _digest(None, texts)
                elif layout == "text":
                    text, = texts
                    if source["format"].lower() == "txt" and source.get("text_mode", "line") == "line":
                        text = text.rstrip("\r\n")
                    digest = _digest(text)
                else:
                    # Preserve conversation boundaries and roles. Converting a
                    # chosen text column is a distinct layout unless declared.
                    digest = raw_hash([layout, [[m.role, m.text] for m in sample.messages]])
        partition = source.get("conversion_split", sample.raw_fields.get("split") if sample else None)
        if partition == "validation":
            partition = "val"
        if partition not in (None, "train", "val", "test"):
            partition = "invalid"
        cursor = self.db.execute("INSERT OR IGNORE INTO audited VALUES (?,?,?,?,?)",
                                 (dataset, path, record.source_record, partition, digest))
        if cursor.rowcount == 0:
            self.counts["duplicate_audit_locations"] += 1

    def load_artifacts(self, root):
        import pyarrow.parquet as pq

        for (dataset,) in self.db.execute("SELECT DISTINCT dataset FROM expected").fetchall():
            directory = (root / dataset).resolve()
            if directory.parent != root:
                raise ValueError("Invalid reconciliation artifact directory")
            manifest = json.loads(Path(self._file(directory / "manifest.json")).read_bytes())
            verify_manifest(directory)
            sources = {entry["source_file"]: str(Path(entry["path"]).resolve()) for entry in manifest["files"]}
            for entry in manifest["files"]:
                path = sources[entry["source_file"]]
                if not self.db.execute("SELECT 1 FROM files WHERE path=? AND sha256=?",
                                       (path, entry["source_sha256"])).fetchone():
                    raise ValueError("Conversion artifacts describe different input bytes")
            for index in ("audit_integrity", "shard_integrity"):
                for name, entry in manifest[index].items():
                    path = (directory / name).resolve()
                    if not path.is_relative_to(directory):
                        raise ValueError("Invalid reconciliation artifact path")
                    digest, = self.db.execute("SELECT sha256 FROM files WHERE path=?", (self._file(path),)).fetchone()
                    if digest != entry["sha256"]:
                        raise ValueError("Conversion artifact changed during verification")
            with (directory / "rejections.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    disposition = "recorded_isolation" if "kept_sample_id" in row else "recorded_rejection"
                    self._artifact(dataset, sources, row, row["split"], disposition)
            for split, info in manifest["splits"].items():
                for name in info["shards"]:
                    with pq.ParquetFile(self._file(directory / name)) as parquet:
                        columns = ["source_file", "source_position", "text"]
                        if "turns" in parquet.schema_arrow.names:
                            columns.append("turns")
                        for batch in parquet.iter_batches(batch_size=1024, columns=columns):
                            for row in batch.to_pylist():
                                self._artifact(dataset, sources, row, split, "recorded_accepted")

    def _artifact(self, dataset, sources, row, split, disposition):
        position = (dataset, sources.get(row["source_file"]), row["source_position"])
        expected = self.db.execute(
            "SELECT split, digest, text_digest, artifact FROM expected WHERE dataset=? AND path=? AND pos=?", position,
        ).fetchone()
        if expected is None or expected[3] is not None:
            self.counts["artifact_location_mismatches"] += 1
            return
        if expected[0] and split != expected[0]:
            self.counts["artifact_partition_mismatches"] += 1
        if disposition == "recorded_accepted":
            turns = row.get("turns")
            # Plain text shards can omit the turns column by configuration.
            if expected[2] != raw_hash(row["text"]) or (
                turns is not None and expected[1] != _digest(row["text"], turns)
            ):
                self.counts["artifact_text_mismatches"] += 1
        self.db.execute("UPDATE expected SET artifact=?,split=? WHERE dataset=? AND path=? AND pos=?",
                        (disposition, split, *position))

    def verify_inputs(self):
        for path, digest in self.db.execute("SELECT path,sha256 FROM files"):
            if sha256_file(path) != digest:
                raise ValueError("Corpus or conversion artifact changed during reconciliation")

    def result(self):
        queries = {
            "conversion_only_files": "SELECT dataset,path FROM coverage WHERE side='conversion' EXCEPT SELECT dataset,path FROM coverage WHERE side='audit'",
            "audit_only_files": "SELECT dataset,path FROM coverage WHERE side='audit' EXCEPT SELECT dataset,path FROM coverage WHERE side='conversion'",
            "conversion_only_records": "SELECT dataset,path,pos FROM expected EXCEPT SELECT dataset,path,pos FROM audited",
            "audit_only_records": "SELECT dataset,path,pos FROM audited EXCEPT SELECT dataset,path,pos FROM expected",
            "text_mismatches": "SELECT 1 FROM expected e JOIN audited a USING(dataset,path,pos) WHERE e.digest IS NOT NULL AND a.digest IS NOT NULL AND e.digest<>a.digest",
            "partition_mismatches": "SELECT 1 FROM expected e JOIN audited a USING(dataset,path,pos) WHERE a.split IS NOT NULL AND (a.split='invalid' OR (e.split IN ('train','val','test') AND a.split<>e.split))",
        }
        differences = dict(self.counts)
        for name, query in queries.items():
            differences[name] = self.db.execute(f"SELECT count(*) FROM ({query})").fetchone()[0]
        artifacts = dict(self.db.execute("SELECT artifact,count(*) FROM expected WHERE artifact IS NOT NULL GROUP BY artifact"))
        if self.verify_artifacts:
            differences["locations_without_artifact"] = self.db.execute(
                "SELECT count(*) FROM expected WHERE artifact IS NULL").fetchone()[0]
        empty = self.db.execute("SELECT NOT EXISTS(SELECT 1 FROM expected WHERE digest IS NOT NULL)").fetchone()[0]
        differences["no_comparable_conversion_text"] = empty
        return dict(status="mismatch" if any(differences.values()) else "match",
                    differences=differences, artifacts=artifacts,
                    audit_records=self.db.execute("SELECT count(*) FROM audited").fetchone()[0],
                    conversion_records=self.db.execute("SELECT count(*) FROM expected").fetchone()[0])


@contextmanager
def open_reconciliation(config_path, root, output, protected):
    config_path = config_path.resolve()
    with TemporaryDirectory() as directory, closing(sqlite3.connect(Path(directory) / "records.db")) as db:
        comparison = _Reconciliation(db, protected, verify_artifacts=output is not None)
        comparison._file(config_path)
        with config_path.open(encoding="utf-8-sig") as stream:
            config = load_corpus_config(stream)
        if not isinstance(config, dict):
            raise ValueError("Expected a conversion configuration mapping")
        comparison.load_plan(config, root or config_path.parent)
        if output is not None:
            comparison.load_artifacts(output.resolve())
        yield comparison
