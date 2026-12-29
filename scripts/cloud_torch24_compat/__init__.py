"""Verify that the executing interpreter loaded the requested local adapter."""

from hashlib import sha256
import os
from pathlib import Path
import sys


def probe_runtime(mode="auto"):
    """Identify the executing interpreter and verify active Torch 2.4 shims."""
    import torch

    if mode not in ("auto", "off", "required"):
        raise ValueError(f"Unknown compatibility mode: {mode}")
    torch24 = torch.__version__.startswith("2.4.")
    requested = os.environ.get("NANOCHAT_TORCH24_COMPAT") == "1"
    actual = sys.modules.get("sitecustomize")
    patches = getattr(actual, "PATCHES", {})
    report = {
        "mode": "native", "torch_version": str(torch.__version__), "torch_path": str(Path(torch.__file__).resolve()),
        "python_version": sys.version, "python_executable": sys.executable,
        "cuda_build": torch.version.cuda, "compatibility": None,
    }
    if not torch24:
        if mode == "required" or requested or patches:
            raise RuntimeError("A native PyTorch run cannot use the Torch 2.4 acceptance adapter")
        return report
    if mode == "off" or not requested or not patches or os.environ.get("TORCHDYNAMO_DISABLE") != "1":
        raise RuntimeError("Torch 2.4 requires NANOCHAT_TORCH24_COMPAT=1 and the project compatibility directory "
                           "at the start of PYTHONPATH before Python starts")
    path = Path(actual.__file__).resolve()
    digest = sha256(path.read_bytes()).hexdigest()
    expected = Path(__file__).with_name("sitecustomize.py").resolve()
    if digest != sha256(expected.read_bytes()).hexdigest():
        raise RuntimeError(f"Compatibility adapter source does not match the project: {path}")
    bindings = {
        "register_load_state_dict_pre_hook": torch.nn.Module.register_load_state_dict_pre_hook,
        "mm_out_dtype": torch.mm,
        "force_eager": torch.compiler.set_stance,
        "sdpa_enable_gqa": torch.nn.functional.scaled_dot_product_attention,
    }
    if not {"mm_out_dtype", "sdpa_enable_gqa"} <= patches.keys() or any(
        bindings.get(name) is not patched for name, patched in patches.items()
    ):
        raise RuntimeError("Compatibility adapter bindings were not applied or were replaced")
    report.update(mode="torch24_compat", compatibility={"path": str(path), "sha256": digest,
                                                        "patches": sorted(patches), "eager_only": True})
    return report
