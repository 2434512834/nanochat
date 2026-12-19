import json
from pathlib import Path

import pytest

from nanochat.agent.session import Session, verify_actions
from scripts.repository_task import package


ROOT = Path("nanochat/agent/examples/repository")


def test_repository_repair():
    spec = json.loads(ROOT.with_suffix(".json").read_bytes())
    env = package(ROOT, spec)["environment"]
    session = Session(env)
    assert not json.loads(session.step('{"tool":"repo_test"}'))["result"]["passed"]
    assert not json.loads(session.step('{"tool":"edit","path":"public.py","old":"500","new":"30"}'))["ok"]
    actions = spec["actions"]
    assert not verify_actions(actions[:-1]+[dict(tool="edit",path="units.py",old="100",new="(100)"),actions[-1]], env)
    actions[1].update(old="cents(max(items))", new="500")
    assert not verify_actions(actions, env)
    assert "max(items)" in (ROOT/"prices.py").read_text()


def test_reject_symlink(tmp_path):
    (tmp_path/"external").symlink_to(ROOT.resolve())
    with pytest.raises(ValueError, match="Unsafe"):
        package(tmp_path, {"include":["external/prices.py"]})



def test_offline_dependency_bundle(tmp_path, monkeypatch):
    from nanochat.agent.repository import build, bundle_digest
    bundle = tmp_path/"prepared"
    (bundle/"python").mkdir(parents=True)
    (bundle/"python"/"price.py").write_text("unit = 17")
    (bundle/"project").mkdir()
    (bundle/"project"/"Makefile").write_text("test:\n\t@python3 main.py\n")
    key = bundle_digest(bundle)
    bundle.rename(tmp_path/key)
    monkeypatch.setenv("NANOCHAT_BUILD_BUNDLES", str(tmp_path))
    files = {"main.py":"from price import unit; print(unit)"}
    spec = dict(bundle=key, argv=["make","test"], expected="17")
    assert build(files,spec)["passed"]
    (tmp_path/key/"python"/"price.py").write_text("unit = 18")
    with pytest.raises(ValueError, match="modified"):
        build(files,spec)


def test_cmake_offline_build(tmp_path, monkeypatch):
    from scripts.build_bundle import install
    from nanochat.agent.repository import build
    from nanochat.agent.tools import Workspace
    project = tmp_path/"package"/"project"
    project.mkdir(parents=True)
    (project/"CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(example LANGUAGES CXX)\n"
        "add_executable(app main.cpp)\nenable_testing()\nadd_test(NAME check COMMAND app)\n")
    (project/"constant.h").write_text("#define VALUE 7")
    store = tmp_path/"bundles"
    key = install(project.parent, store)
    assert install(project.parent, store) == key
    monkeypatch.setenv("NANOCHAT_BUILD_BUNDLES", str(store))
    files = {"main.cpp": '#include "constant.h"\nint main(){return VALUE-7;}'}
    spec = dict(bundle=key, setup=[["cmake","-S",".","-B","out","-G","Ninja"],
                ["cmake","--build","out"]], argv=["ctest","--test-dir","out"])
    workspace = Workspace(dict(build=spec,files=files))
    assert workspace.handle("read",dict(path="constant.h"))["data"] == ["#define VALUE 7"]
    assert workspace.handle("list",dict(prefix="main"))["data"] == ["main.cpp"]
    assert build(files,spec)["passed"]
    assert not build({"main.cpp":"syntax error"},spec)["passed"]
    assert not (project/"out").exists()
