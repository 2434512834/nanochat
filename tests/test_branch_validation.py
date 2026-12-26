import pytest

from scripts.bench_attention import kv_heads


@pytest.mark.parametrize("name,count", [("mqa", 1), ("gqa-1", 1), ("gqa-2", 2),
                                         ("gqa-4", 4), ("gqa-8", 8), ("mha", 8)])
def test_benchmark_head_mapping(name, count):
    assert kv_heads(name) == count


@pytest.mark.parametrize("name", ["typo", "gqa-3", "gqa-12", ""])
def test_no_silent_mha(name):
    with pytest.raises(ValueError, match="Unknown attention"):
        kv_heads(name)


def test_optional_metadata(monkeypatch):
    from scripts import audit_attention_math as audit
    def missing(name):
        raise audit.importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(audit.importlib.metadata, "version", missing)
    assert audit.optional_version("flash_attn") is None


def test_cache_and_resume():
    from scripts.branch_validation import probe
    result = probe("mqa", "cpu", 42)
    assert result["causal"] and result["cache_ok"] and result["replay"]
    assert all(result["updated"])


def test_audit_regression_nodes_collect():
    """A renamed test once stopped the entire audit before its first case."""
    import subprocess
    import sys
    from scripts.validation.training import ROOT

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         "@tests/audit_regressions.txt"],
        cwd=ROOT, text=True, capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    nodes = [line for line in result.stdout.splitlines() if line.startswith("tests/") and "::" in line]
    assert nodes and len(nodes) == len(set(nodes)), "Empty or overlapping audit selection"


def test_lifecycle_completion_nodes_collect():
    import subprocess
    import sys
    from scripts.validation.training import ROOT, STAGES

    nodes = ["tests/" + node for stage in ("distill", "dpo") for node in STAGES[stage]]
    subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q",
                    "-p", "no:cacheprovider", *nodes], cwd=ROOT, check=True, timeout=120)
