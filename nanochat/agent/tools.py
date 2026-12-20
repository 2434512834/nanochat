"""Per-episode workspace. Model paths are virtual keys, never host paths."""
import csv
import io
import math
import statistics
from pathlib import PurePosixPath

from . import database, sandbox

TOOLS = {"list", "read", "write", "edit", "move", "delete", "python", "test",
         "stats", "document", "search", "sql", "project_test", "repo_test", "repo_search"}


def path(value):
    if (not isinstance(value, str) or not value or len(value) > 256 or "\\" in value
            or ":" in value or "\x00" in value or PurePosixPath(value).is_absolute()
            or any(p in ("", ".", "..") for p in value.split("/"))):
        raise ValueError("Expected a relative virtual file path")
    return value


def check_files(files, *, repository=False):
    if (not isinstance(files, dict) or len(files) > (2048 if repository else 128) or
            any(not isinstance(v, str) or len(v) > (524288 if repository else 65536) for v in files.values())
            or sum(map(len, files.values())) > (8388608 if repository else 262144)):
        raise ValueError("File quota exceeded")
    for name in files:
        path(name)


def page(a, items):
    start, count = a.get("start", 0), a.get("count", 20)
    if type(start) is not int or type(count) is not int or start < 0 or not 1 <= count <= 64:
        raise ValueError("Use start >= 0 and count in [1,64]")
    return dict(start=start, total=len(items), data=items[start:start+count])


class Workspace:
    def __init__(self, env):
        self.files = dict(env.get("files", {}))
        self.build = env.get("build")
        self.editable = set(env.get("editable", []))
        check_files(self.files, repository=self.build is not None)
        self.documents = {k:v.splitlines() for k,v in env.get("documents", {}).items()}
        self.tables = env.get("tables", {})
        self.public = env.get("public_tests", {})

        self._sources = None

    @property
    def sources(self):
        if not self.build or not self.build.get("bundle"):
            raise ValueError("Expected a repository bundle")
        if self._sources is None:
            from .snapshot import Sources
            self._sources = Sources(self.build)
        return self._sources

    def project(self, suite, *, feedback=False):
        # Each function runs in a fresh sandbox. Only JSON values cross file boundaries.
        pipeline, tests = suite["pipeline"], suite["tests"]
        if not 1 <= len(pipeline) <= 8 or not 1 <= len(tests) <= 32:
            raise ValueError("Invalid project suite size")
        for i, case in enumerate(tests):
            value = case["input"]
            for filename, function in pipeline:
                value = sandbox.run_function(self.files[path(filename)], function, [value])
            from nanochat.rewards import same
            if not same(value, case["expected"]):
                return dict(passed=False, index=i, actual=value, expected=case["expected"]) if feedback else False
        return dict(passed=True, count=len(tests)) if feedback else True

    def handle(self, tool, a):
        if tool == "repo_search":
            return self.sources.search(self.files, a)
        if tool == "repo_test":
            from .repository import build
            return build(self.files, self.build)
        if tool == "project_test":
            return self.project(self.public["project"], feedback=True)
        if tool == "list":
            if self.build and self.build.get("bundle"):
                prefix = a.get("prefix","")
                names = self.files.keys() | self.sources.index.keys()
                return page(a,sorted(name for name in names if name.startswith(prefix)))
            return sorted(self.files)
        if tool in {"read", "write", "edit", "move", "delete", "python", "test"}:
            name = path(a["path"])
            if tool == "read":
                if name not in self.files and self.build and self.build.get("bundle"):
                    return page(a, self.sources.text(name).splitlines())
                return page(a, self.files[name].splitlines())
            if tool == "python":
                return sandbox.run_function(self.files[name], a["function"], a.get("args", []))
            if tool == "test":
                return sandbox.run_tests(self.files[name], self.public[name], feedback=True)
            updated = self.files.copy()
            if self.build and "overlay" in self.build:
                from .repository import permitted
                from .snapshot import safe
                if tool not in {"edit", "write"} or not permitted(safe(name), self.editable):
                    raise ValueError("Read-only repository file")
                if name in self.sources.index and name not in updated:
                    updated[name] = self.sources.text(name)
                elif any(p in self.sources.index for p in map(str, PurePosixPath(name).parents)) or any(
                        k.startswith(name+"/") for k in self.sources.index):
                    raise ValueError("File and directory conflict")
            elif self.build is not None and (name not in self.editable or
                    (tool == "move" and path(a["to"]) not in self.editable)):
                raise ValueError("Read-only repository file")
            if tool == "write":
                updated[name] = a["text"]
            elif tool == "edit":
                old = a["old"]
                if not old or updated[name].count(old) != 1:
                    raise ValueError("Expected a unique match")
                updated[name] = updated[name].replace(old, a["new"], 1)
            elif tool == "move":
                dest = path(a["to"])
                if dest in updated:
                    raise ValueError("Destination exists")
                updated[dest] = updated.pop(name)
            else:
                del updated[name]
            check_files(updated, repository=self.build is not None)
            self.files = updated
            return dict(changed=name)
        if tool == "stats":
            rows = (csv.DictReader(io.StringIO(self.files[path(a["path"])]))
                    if "path" in a else self.tables[a["table"]])
            values = [float(r[a["column"]]) for r in rows]
            if not values or not all(map(math.isfinite, values)):
                raise ValueError("Expected finite numeric column")
            result = dict(count=len(values), sum=math.fsum(values), mean=statistics.fmean(values),
                          median=statistics.median(values), min=min(values), max=max(values))
            if "operation" in a:
                op = a["operation"]
                if op not in ("mean", "median", "sum", "max"):
                    raise ValueError("Unsupported stats operation")
                return {op: result[op]}
            return result
        if tool == "document":
            key = a["id"]
            return page(a, self.documents[key])
        if tool == "search":
            words = set(a["query"].casefold().split())
            if not 1 <= len(words) <= 16:
                raise ValueError("Expected 1 to 16 search terms")
            matches = []
            for key, lines in self.documents.items():
                for i,line in enumerate(lines):
                    folded = line.casefold()
                    hits = sum(w in folded for w in words)
                    if hits:
                        matches.append((-hits,key,i))
            top = sorted(matches)[:5]
            return [dict(id=key,line=i,text=self.documents[key][i][:256]) for _,key,i in top]
        if tool == "sql":
            return database.query(self.tables, a["query"])
        raise ValueError("Tool unavailable")
