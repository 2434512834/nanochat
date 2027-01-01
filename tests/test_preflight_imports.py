"""A distribution record alone is insufficient for offline training."""
import pytest

from scripts.validation import preflight
from scripts.validation.__main__ import options


@pytest.mark.parametrize("failure", [ModuleNotFoundError("huggingface_hub"), OSError("missing .so"), None])
def test_preflight_requires_loadable_dependencies(monkeypatch, tmp_path, failure):
    ctx = options(["--output", str(tmp_path), "--disk-gib", "0"])
    monkeypatch.setattr(preflight, "inspect_hardware", lambda ctx: {})
    monkeypatch.setattr(preflight.importlib.metadata, "version", lambda name: {
        "torch": "2.9.1", "tiktoken": "0.11.0", "kernels": "0.11.7",
        "jieba": "0.42.1", "regex": "2025.9.1",
    }.get(name, "99.0"))
    seen = []

    def probe(name):
        seen.append(name)
        if name == "kernels" and failure:
            raise failure

    monkeypatch.setattr(preflight, "import_module", probe)
    result = preflight.run(ctx)
    assert {"kernels", "torch", "yaml"}.issubset(seen)
    assert "pyyaml" not in seen
    if failure:
        assert result["status"] == "BLOCKED"
        assert "Cannot import kernels 0.11.7" in result["reason"]
        assert str(failure) in result["reason"]
    else:
        assert result["status"] == "PASS"
