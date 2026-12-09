"""Write direct repository import edges and declarations for the audited entry points."""

import ast
import argparse
from collections import deque
import json
from pathlib import Path
import subprocess


ENTRYPOINTS = {
    "profile": ["data/base/profile_base_dialogue.py"],
    "production": ["data/base/prepare_base_dialogue.py", "data/base/prepare_pretrain_data.py",
                   "nanochat/data_loaders/dataloader.py"],
    "auxiliary": ["data/base/dialogue_language_evaluation.py", "data/base/measure_dialogue_packing.py",
                  "data/base/semantic_dialogue_audit.py", "scripts/data/semantic_audit.py",
                  "data/base/sample_lccc.py", "data/acquisition/download_hf_dataset_full.py"],
    "test": ["tests/data/test_profile_base_dialogue.py", "tests/data/test_dialogue_cleaner_consistency.py",
             "tests/data/test_prepare_base_dialogue.py", "tests/data/test_raw_format_ingestion.py",
             "tests/data/test_semantic_audit_workflow.py", "tests/training/test_base_packing.py",
             "tests/tokenizer/test_tokenizer_artifact_full_contract.py"],
}


def tracked_modules(revision):
    files = subprocess.check_output(["git", "ls-tree", "-r", "-z", "--name-only", revision]).decode().split("\0")
    return {
        file.removesuffix(".py").replace("/", ".").removesuffix(".__init__"): file
        for file in files if file.endswith(".py")
    }


def inspect_file(file, local, revision):
    source = subprocess.check_output(["git", "show", f"{revision}:{file}"])
    tree = ast.parse(source, filename=file)
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node
    imports, symbols = [], []
    for node in ast.walk(tree):
        scopes, conditions = [], []
        p = getattr(node, "parent", None)
        while p is not None:
            if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scopes.append(p.name)
            if isinstance(p, (ast.If, ast.Try)):
                conditions.append(p.lineno)
            p = getattr(p, "parent", None)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append({"name": ".".join([*reversed(scopes), node.name]), "line": node.lineno,
                            "end": node.end_lineno})
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            package = file.removesuffix(".py").replace("/", ".").split(".")[:-1]
            stem = ".".join([*package[:len(package) + 1 - node.level], node.module or ""]).rstrip(".") if node.level else node.module
            names = [stem] if stem else []
            names.extend(f"{stem}.{a.name}" for a in node.names if f"{stem}.{a.name}" in local)
        for name in names:
            deps = list(dict.fromkeys(local[".".join(name.split(".")[:i])]
                                      for i in range(1, len(name.split(".")) + 1)
                                      if ".".join(name.split(".")[:i]) in local))
            imports.append({"module": name, "local_edges": [d for d in deps if d != file], "line": node.lineno,
                            "scope": ".".join(reversed(scopes)) or "module", "conditions": sorted(conditions)})
    return {"imports": sorted(imports, key=lambda v: (v["line"], v["module"])),
            "symbols": sorted(symbols, key=lambda v: v["line"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", args.revision], text=True).strip()
    local = tracked_modules(revision)
    inventory = {}
    for group, entries in ENTRYPOINTS.items():
        todo = deque(entries)
        visited = set()
        while todo:
            file = todo.popleft()
            if file in visited:
                continue
            visited.add(file)
            if file not in inventory:
                inventory[file] = inspect_file(file, local, revision)
                inventory[file].update(entry_reachability=[], imported_by=[])
            inventory[file]["entry_reachability"].append(group)
            todo.extend(dep for row in inventory[file]["imports"] for dep in row["local_edges"])
    for file, item in inventory.items():
        for dep in sorted({dep for row in item["imports"] for dep in row["local_edges"]}):
            inventory[dep]["imported_by"].append(file)
    output = {"revision": revision, "entries": ENTRYPOINTS, "files": inventory}
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
