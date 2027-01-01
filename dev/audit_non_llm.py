"""Run from the repository root. Emit Markdown evidence to stdout."""
import ast
import json
import re
import subprocess
from pathlib import Path


def main() -> None:
    paths = sorted(set(subprocess.check_output(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"]
    ).decode().strip("\0").split("\0")))
    sinks = re.compile(
        r"^(?:subprocess\..*|os\.(?:system|popen|exec\w+)|exec|eval|compile|"
        r"pickle\.load\w*|torch\.load|.*(?:generate_steps|generate_batch|render_for_completion|"
        r"render_next_turn|collect_generation|use_calculator|_advance_calculator|execute_code|"
        r"score_completion|answer_for|integer_answer|format_answer|extract_answer|"
        r"run_module|_oracle|_digits|_reverse_int|\.evaluate|\.reward|\.generate))$"
    )
    print("## 文件与调用点索引\n")
    print("范围为 git ls-files -co --exclude-standard。Python 按 AST 列定义起始行及敏感调用行，"
          "Shell 列非注释行，Notebook 列代码单元。其他文件按路径登记。索引是静态候选，"
          "同名函数可能误报，实际用途见专项判定。\n")
    print(f"共 {len(paths)} 个路径，其中 {sum(p.endswith('.py') for p in paths)} 个 Python 文件。\n")
    for path in paths:
        p = Path(path)
        if not p.is_file():
            continue
        print(f"### {path}\n" if p.suffix in {".py", ".sh", ".ipynb"} else f"- `{path}`")
        if p.suffix == ".sh":
            print("执行及配置行", ", ".join(str(i) for i, line in enumerate(p.read_text().splitlines(), 1)
                                        if line.strip() and not line.lstrip().startswith("#")), "\n")
        elif p.suffix == ".ipynb":
            for i, cell in enumerate(json.loads(p.read_text())["cells"]):
                if cell["cell_type"] == "code":
                    lines = "".join(cell["source"]).splitlines()
                    print(f"- 单元 {i}，{len(lines)} 行，执行候选行",
                          [j for j, line in enumerate(lines, 1) if re.search(r"^!|subprocess|exec\(|eval\(", line)])
            print()
        elif p.suffix == ".py":
            tree = ast.parse(p.read_bytes(), path)
            definitions, hits = [], []

            class Calls(ast.NodeVisitor):
                scope = "<module>"

                def visit_FunctionDef(self, node):
                    previous = self.scope
                    self.scope = node.name
                    definitions.append(f"{node.name}:{node.lineno}")
                    self.generic_visit(node)
                    self.scope = previous

                visit_AsyncFunctionDef = visit_FunctionDef

                def visit_Call(self, node):
                    name = ast.unparse(node.func)
                    if sinks.fullmatch(name):
                        hits.append(f"{self.scope} → {name}:{node.lineno}")
                    self.generic_visit(node)

            Calls().visit(tree)
            print("定义", "`" + ", ".join(definitions or ["模块级"]) + "`\n")
            if hits:
                print("调用", "`" + ", ".join(hits) + "`\n")


if __name__ == "__main__":
    main()
