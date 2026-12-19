"""Package an approved Git tree without checking it out or executing repository hooks."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .repository import bundle_mount, permitted
from .session import validate_interactive, verify_actions
from .tools import path


class BinarySource(ValueError):
    pass


def safe(name):
    path(name)
    if any(p.lower() == ".git" or p.lower().startswith(".env") for p in name.split("/")):
        raise ValueError(f"Unsafe Git entry: {name}")
    if any(ord(c) < 32 for c in name):
        raise ValueError("Invalid filename")
    return name


def package_git(root, spec, revision):
    from scripts.build_bundle import install
    git = ["git", "--no-replace-objects", "-C", str(root.resolve(strict=True))]
    commit = subprocess.check_output(git + ["rev-parse", "--verify", "--end-of-options",
                                             revision+"^{commit}"], text=True).strip()
    tree = subprocess.check_output(git + ["ls-tree", "-rz", "--full-tree", commit])
    env = deepcopy(spec["environment"])
    scope = env["editable"]
    if not isinstance(scope, list) or not scope:
        raise ValueError("Declare editable file or directory paths")
    for name in scope:
        safe(name)
    include = spec.get("include")
    if include is not None and (not isinstance(include, list) or not include):
        raise ValueError("Expected nonempty include list")
    for name in include or []:
        safe(name)
    store = Path(os.environ["NANOCHAT_BUILD_BUNDLES"])
    with TemporaryDirectory() as tmp:
        bundle = Path(tmp)
        if env["build"].get("bundle"):
            dep = Path(bundle_mount(env["build"], {})[1])
            if (dep/"project").exists():
                raise ValueError("Dependency bundle already has project sources")
            shutil.copytree(dep, bundle, dirs_exist_ok=True)
        project = bundle/"project"
        project.mkdir()
        total = count = 0
        with subprocess.Popen(git+["cat-file", "--batch"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as reader:
            for record in tree.split(b"\0"):
                if not record:
                    continue
                header, raw = record.split(b"\t", 1)
                name = raw.decode()
                if include and not permitted(name, include):
                    continue
                safe(name)
                mode, kind, oid = header.split()
                if kind != b"blob" or mode not in (b"100644", b"100755"):
                    raise ValueError(f"Unsupported symlink or submodule: {name}")
                reader.stdin.write(oid+b"\n")
                reader.stdin.flush()
                actual, kind, size = reader.stdout.readline().split()
                if actual != oid or kind != b"blob":
                    raise ValueError("Unexpected Git object")
                total += int(size)
                if total > 1536 * 1024**2:
                    raise ValueError("Snapshot exceeds 1.5 GiB, narrow include paths")
                dest = project/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as out:
                    remaining = int(size)
                    while remaining:
                        chunk = reader.stdout.read(min(remaining, 1024**2))
                        if not chunk:
                            raise ValueError("Truncated Git object")
                        out.write(chunk)
                        remaining -= len(chunk)
                if reader.stdout.read(1) != b"\n":
                    raise ValueError("Malformed Git object")
                dest.chmod(0o755 if mode == b"100755" else 0o644)
                count += 1
            reader.stdin.close()
            if reader.wait() or not count:
                raise ValueError("Empty or incomplete Git snapshot")
        if any(not (project/p).exists() for p in [*scope, *(include or [])]):
            raise ValueError("Missing included or editable path")
        key = install(bundle, store)
    for build in (env["build"], env["goal"]["build"]):
        build.update(bundle=key, overlay=scope)
    env.update(interactive=True, files={})
    validate_interactive("agent", [], env)
    row = dict(prompt=spec["prompt"], verifier="agent", environment=env,
               repository=dict(commit=commit, files=count, bytes=total, bundle=key))
    if "actions" in spec:
        if not verify_actions(spec["actions"], env):
            raise ValueError("Reference repair did not pass verification")
        row["answer"] = json.dumps(spec["actions"], ensure_ascii=False)
    return row


class Sources:
    """Verify the tree once per episode, and verify each reopened file against its digest."""
    def __init__(self, build):
        self.index = {}
        self.root = Path(bundle_mount(build, {}, index=self.index)[1])/"project"

    def text(self, name):
        if name not in self.index or self.index[name][0] > 2097152:
            raise ValueError("Missing or oversized repository source")
        target = self.root/name
        if target.resolve() != target or not target.is_file():
            raise ValueError("Repository source changed")
        with target.open("rb") as stream:
            raw = stream.read(2097153)
        if hashlib.sha256(raw).digest() != self.index[name][1]:
            raise ValueError("Repository source changed")
        if b"\0" in raw:
            raise BinarySource("Binary repository source")
        return raw.decode("utf8")

    def search(self, files, action):
        query, prefix = action["query"], action.get("prefix", "")
        start = action.get("start", 0)
        if (not isinstance(query, str) or not 1 <= len(query) <= 256 or
                type(start) is not int or start < 0 or not isinstance(prefix, str)):
            raise ValueError("Expected literal query, prefix and nonnegative start")
        hits, seen, skipped = [], 0, 0
        for name in sorted(self.index.keys() | files.keys()):
            if not name.startswith(prefix):
                continue
            if name not in files and self.index[name][0] > 2097152:
                skipped += 1
                continue
            try:
                text = files[name] if name in files else self.text(name)
            except (UnicodeDecodeError, BinarySource):
                skipped += 1
                continue
            if query not in text:
                continue
            for i, line in enumerate(text.splitlines()):
                pos = line.find(query)
                if pos < 0:
                    continue
                if seen >= start:
                    if len(hits) == 5:
                        return dict(data=hits, next=seen, skipped=skipped)
                    hits.append(dict(path=name, line=i, text=line[max(0,pos-60):pos+180]))
                seen += 1
        return dict(data=hits, next=None, skipped=skipped)


def patch(workspace):
    """Generate a git-apply compatible diff from the isolated editable overlay."""
    with TemporaryDirectory() as tmp:
        before, after = Path(tmp)/"a", Path(tmp)/"b"
        before.mkdir()
        after.mkdir()
        for name, text in workspace.files.items():
            safe(name)
            original = workspace.sources
            if name in original.index:
                dest = before/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(original.text(name).encode())
            dest = after/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(text.encode())
            if name in original.index and (original.root/name).stat().st_mode & 0o111:
                (before/name).chmod(0o755)
                dest.chmod(0o755)
        diff = subprocess.run(["git", "diff", "--no-index", "--no-ext-diff", "--no-textconv",
                               "--no-prefix", "--no-color", "a", "b"], cwd=tmp, stdout=subprocess.PIPE,
                              env={"PATH":"/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM":"1", "HOME":tmp})
        if diff.returncode not in (0, 1):
            raise ValueError("Could not export patch")
        return diff.stdout
