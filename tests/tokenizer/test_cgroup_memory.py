from types import SimpleNamespace

import pytest

from scripts.tokenizer import tok_train_validation as validation


@pytest.fixture
def cgroup(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    mount = tmp_path / "memory"
    leaf = mount / "job"
    leaf.mkdir(parents=True)
    return proc, mount, leaf


@pytest.mark.parametrize(("family", "limit_name", "usage_name", "host", "limit"), [
    ("cgroup2", "memory.max", "memory.current", 128, 16),
    ("cgroup", "memory.limit_in_bytes", "memory.usage_in_bytes", 64, 8),
])
def test_budget_applies_container_and_user_limits(cgroup, monkeypatch, family, limit_name, usage_name, host, limit):
    proc, mount, leaf = cgroup
    controllers = "" if family == "cgroup2" else "memory"
    (proc / "cgroup").write_text(f"0:{controllers}:/docker/root/job\n")
    (proc / "mountinfo").write_text(f"1 2 0:3 /docker/root {mount} ro - {family} cgroup rw,memory\n")
    (mount / limit_name).write_text(str(limit * validation.GIB))
    (mount / usage_name).write_text(str(limit * validation.GIB * 3 // 4))
    (leaf / limit_name).write_text(str(limit * validation.GIB))
    (leaf / usage_name).write_text("0")
    detect = validation._cgroup_memory_headroom
    monkeypatch.setattr(validation, "_cgroup_memory_headroom", lambda: detect(proc))
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=host * validation.GIB))
    for request, expected in ((None, limit // 4), (32, limit // 4), (0, limit // 4), (1, 1)):
        result = validation.tokenizer_training_resource_preflight(memory_budget_gib=request)
        assert result["safe_budget_bytes"] == expected * validation.GIB * 9 // 10


def test_cgroup_unlimited_missing_and_malformed(cgroup):
    proc, mount, leaf = cgroup
    assert validation._cgroup_memory_headroom(proc) is None
    (proc / "cgroup").write_text("0::/job\n")
    (proc / "mountinfo").write_text(f"1 2 0:3 / {mount} ro - cgroup2 cgroup rw\n")
    (mount / "memory.max").write_text("max")
    assert validation._cgroup_memory_headroom(proc) is None
    (leaf / "memory.max").write_text("broken")
    with pytest.raises(ValueError, match="cgroup memory headroom"):
        validation._cgroup_memory_headroom(proc)
    (leaf / "memory.max").write_text("1024")
    (leaf / "memory.current").write_text("2000")
    assert validation._cgroup_memory_headroom(proc) == 0
