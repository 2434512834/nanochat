"""Check module and documented CLI references without requiring a GPU."""

import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("nanochat", "scripts", "tasks", "tools", "experiments")


class EntrypointContractTests(unittest.TestCase):
    def test_internal_import_modules_exist(self):
        missing = []
        for package in PACKAGES:
            for path in (ROOT / package).rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level == 0:
                        names = [node.module] if node.module else []
                    elif isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    else:
                        continue
                    for name in names:
                        if name.split(".")[0] not in PACKAGES:
                            continue
                        target = ROOT.joinpath(*name.split("."))
                        if not target.is_dir() and not target.with_suffix(".py").is_file():
                            missing.append(f"{path.relative_to(ROOT)}:{node.lineno}: {name}")
        self.assertEqual(missing, [])

    def test_documented_python_module_commands_exist(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        modules = set(re.findall(r"\b(?:python|python3)\s+-m\s+(scripts\.\w+)", readme))
        self.assertTrue(modules)
        for name in sorted(modules):
            with self.subTest(module=name):
                self.assertTrue(ROOT.joinpath(*name.split(".")).with_suffix(".py").is_file())
