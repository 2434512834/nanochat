import json
import subprocess

import pytest

from nanochat.agent.__main__ import run
from nanochat.agent.snapshot import package_git
from nanochat.agent.tools import Workspace


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_BUILD_BUNDLES", str(tmp_path/"store"))
    root = tmp_path/"checkout"
    root.mkdir()
    git(root, "init", "-q")
    (root/"src").mkdir()
    (root/"src/main.py").write_text("print(10)\n")
    (root/"test.py").write_text("import src.main\n")
    git(root, "add", ".")
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "init")
    spec = dict(prompt="Fix output", environment=dict(
        tools=["repo_search", "repo_test", "read", "list", "edit", "write"], editable=["src"],
        build=dict(argv=["python3", "test.py"], expected="12"),
        goal=dict(build=dict(argv=["python3", "-B", "src/main.py"], expected="12"))))
    return root, spec


def test_large_repo(tmp_path, monkeypatch):
    root, spec = fixture(tmp_path, monkeypatch)
    for index in range(2100):
        (root/f"module{index}.txt").write_text("read only\n")
    git(root, "add", ".")
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "large")
    (root/".env").write_text("untracked secret")
    (root/"test.py").write_text("uncommitted work")
    row = package_git(root, spec, "HEAD")
    assert "answer" not in row and row["repository"]["files"] == 2102
    space = Workspace(row["environment"])
    assert space.handle("list", {})["total"] == 2102
    assert space.handle("read", dict(path="test.py"))["data"] == ["import src.main"]
    assert space.handle("repo_search", dict(query="read only"))["next"] == 5
    for name in ["test.py", "src2/other", "src/../test.py", "src/.env", "/etc/passwd"]:
        with pytest.raises(ValueError):
            space.handle("write", dict(path=name, text="bad"))
    actions = [dict(tool="repo_search", query="print("), dict(tool="repo_test"),
               dict(tool="edit", path="src/main.py", old="10", new="12"),
               dict(tool="write", path="src/new.py", text="n=3\n"),
               dict(tool="repo_search", query="print(12)"), dict(tool="repo_test"), dict(tool="finish")]
    patch = tmp_path/"repair.patch"
    result = run(row, lambda messages, i: json.dumps(actions[i]), patch_path=patch)
    assert result["passed"]
    assert not json.loads(result["trace"][1]["observation"])["result"]["passed"]
    assert "src/main.py" in result["trace"][4]["observation"]
    git(root, "apply", "--check", str(patch))
    assert (root/"src/main.py").read_text() == "print(10)\n"
    assert not (root/"src/new.py").exists()
    assert "10" in space.handle("read", dict(path="src/main.py"))["data"][0]
    (space.sources.root/"src/main.py").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        space.handle("read", dict(path="src/main.py"))


def test_git_reject_symlink_and_filter(tmp_path, monkeypatch):
    root, spec = fixture(tmp_path, monkeypatch)
    (root/"link").symlink_to("test.py")
    git(root, "add", "link")
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "link")
    with pytest.raises(ValueError, match="symlink"):
        package_git(root, spec, "HEAD")
    spec["include"] = ["src", "test.py"]
    assert package_git(root, spec, "HEAD")["repository"]["files"] == 2


def test_keep_task_and_latest_complete_turn():
    from nanochat.agent.__main__ import recent_history

    class Tokenizer:
        def render_for_completion(self, prompt, max_tokens=None):
            return list(range(len(prompt["messages"])))

    history = [{"role": "user", "content": "task"}]
    for n in range(3):
        history.extend([dict(role="assistant", content=str(n)), dict(role="user", content="ok")])
    assert recent_history(history, Tokenizer(), 4) == [history[0], *history[-2:]]
    assert len(history) == 7
