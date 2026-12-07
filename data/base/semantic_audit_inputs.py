"""Validate the existing profile index and resolve sampled source records."""

from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

from data.base.dialogue_profile_reader import iter_profile_records
from data.base.dialogue_profile_report import verify_report
from data.base.prepare_base_dialogue import adapt_dialogue
from nanochat.fingerprints import sha256_file, strict_json_loads


@contextmanager
def verified_index(profile):
    profile = Path(profile)
    verify_report(profile)
    manifest = strict_json_loads((profile / "manifest.json").read_bytes())
    if manifest["status"] != "complete" or not manifest.get("inputs"):
        raise ValueError("a complete profile with source inputs is required")
    if not manifest["settings"].get("semantic_sampling"):
        raise ValueError("profile must be built with --semantic-sample-per-stratum")
    path = profile.parent / f".{profile.name}.checkpoint" / "state.sqlite"
    if path.is_symlink() or not path.is_file():
        raise ValueError("profile index state.sqlite is missing or unsafe")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA temp_store = FILE")
        db.execute("BEGIN")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite index integrity check failed")
        if db.execute("SELECT signature FROM identity WHERE id = 1").fetchone() != (manifest["signature"],):
            raise ValueError("profile and index snapshot differ")
        progress = dict((file, (cursor, complete)) for file, cursor, complete in db.execute("SELECT * FROM progress"))
        indexed = {file: (count, eligible, first, last) for file, count, eligible, first, last in db.execute(
            "SELECT file, COUNT(*), COUNT(semantic_script), MIN(cursor), MAX(cursor) FROM record_index GROUP BY file"
        )}
        files = []
        if progress.keys() != set(range(len(manifest["inputs"]))) or indexed.keys() - progress.keys():
            raise ValueError("index file coverage differs from the profile manifest")
        for file, entry in enumerate(manifest["inputs"]):
            cursor, complete = progress[file]
            count, eligible, first, last = indexed.get(file, (0, 0, None, None))
            if not complete or count != cursor or (count and (first != 1 or last != cursor)):
                raise ValueError(f"incomplete index records for {entry['path']}")
            source = Path(entry["path"])
            if source.stat().st_size != entry["size"] or "sha256:" + sha256_file(source) != entry["sha256"]:
                raise ValueError(f"source no longer matches the profile: {source}")
            files.append({**entry, "indexed": count, "eligible": eligible, "excluded": count - eligible})
        yield db, manifest, files


def sample_texts(bundle):
    by_path = defaultdict(dict)
    for row in bundle["samples"]:
        key = (row["line"], row["record"])
        if key in by_path[row["file"]]:
            raise ValueError("duplicate sample source location")
        by_path[row["file"]][key] = row
    for path, expected in by_path.items():
        source = Path(path)
        digest = "sha256:" + sha256_file(source)
        if any(row["file_sha256"] != digest for row in expected.values()):
            raise ValueError(f"sample source hash mismatch: {path}")
        remaining = dict(expected)
        for loc, fingerprint, raw, error in iter_profile_records(source):
            row = remaining.pop((loc.get("line"), loc.get("record")), None)
            if row is not None:
                if error or fingerprint != row["raw_sha256"]:
                    raise ValueError(f"sample record hash mismatch: {path}")
                messages = adapt_dialogue(raw, bundle["source_format"])
                text = "\n\n".join(f"{message['role']}: {message['content']}" for message in messages)
                yield row, text
            if not remaining:
                break
        if remaining or "sha256:" + sha256_file(source) != digest:
            raise ValueError(f"could not verify all sampled source records: {path}")
