"""Shared, opt-in offline policy for local training and evaluation."""

from __future__ import annotations

import os
import importlib.util
import zipfile
from pathlib import Path, PurePosixPath


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}
_guard_installed = False


def _deny_external(event, args):
    """Enforce the managed launcher policy for Python sockets. Local IPC remains available."""
    if event not in {"socket.connect", "socket.sendto", "socket.getaddrinfo",
                     "socket.gethostbyname", "socket.gethostbyaddr"}:
        return
    if os.environ.get("NANOCHAT_DENY_EXTERNAL") != "1" or not offline_enabled():
        return
    import ipaddress
    if event in {"socket.connect", "socket.sendto"}:
        address = args[1]
        if not isinstance(address, tuple):  # Unix-domain socket
            return
        host = address[0]
    else:
        host = args[0]
    if host in (None, "localhost", b"localhost"):
        return
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise PermissionError(f"NANOCHAT_OFFLINE blocked {event} for external destination {host!r}")
TOKENIZER_SNAPSHOT_FILENAME = "tokenizer.json"
TOKENIZER_BYTES_FILENAME = "token_bytes.pt"


def offline_enabled(environ=None) -> bool:
    """Read NANOCHAT_OFFLINE without silently accepting a misspelled value."""
    value = (os.environ if environ is None else environ).get("NANOCHAT_OFFLINE", "0").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError("NANOCHAT_OFFLINE must be 1 or 0 (true/false is also accepted)")


def configure_offline_environment() -> bool:
    """Tell libraries that support local-only loading to avoid network calls."""
    if not offline_enabled():
        return False
    global _guard_installed
    if os.environ.get("NANOCHAT_DENY_EXTERNAL") == "1" and not _guard_installed:
        import sys
        sys.addaudithook(_deny_external)
        _guard_installed = True
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if os.environ.get("WANDB_MODE") != "disabled":
        os.environ["WANDB_MODE"] = "offline"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return True


def require_local_resource(path: str | Path, *, description: str) -> Path:
    """Reject a missing local dependency before entering a network path."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{description} is missing at {path}; NANOCHAT_OFFLINE=1 forbids downloading it")
    return path


def _base_dir(base_dir: str | Path | None) -> Path:
    if base_dir is not None:
        return Path(base_dir).expanduser()
    configured = os.environ.get("NANOCHAT_BASE_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "nanochat"


def _task_cache_issues(base: Path, repo_id: str, subset: str, split: str) -> list[str]:
    from nanochat.task_cache_integrity import shard_issue
    from nanochat.training_routes.admission import parse_training_json
    directory = base / "task_data" / repo_id.replace("/", "--") / subset / split
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return [f"task {repo_id}/{subset}/{split}: missing {manifest_path}"]
    try:
        manifest = parse_training_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"task {repo_id}/{subset}/{split}: unreadable manifest {manifest_path}: {error}"]
    if (not isinstance(manifest, dict) or manifest.get("cache_version") != 1
            or manifest.get("repo_id") != repo_id or manifest.get("subset") != subset
            or manifest.get("split") != split):
        return [f"task {repo_id}/{subset}/{split}: cache version or identity mismatch at {manifest_path}"]
    files = manifest.get("files")
    if (not isinstance(files, list) or not files or len(files) != len(set(map(str, files)))
            or any(not isinstance(name, str) or Path(name).name != name
                   or "/" in name or "\\" in name or not name.endswith(".parquet") for name in files)):
        return [f"task {repo_id}/{subset}/{split}: invalid shard list in {manifest_path}"]
    return [f"task {repo_id}/{subset}/{split}: {issue}" for name in files
            if (issue := shard_issue(directory, name, manifest.get("integrity"))) is not None]


def _eval_bundle_issues(base: Path) -> list[str]:
    directory = base / "eval_bundle"
    if directory.is_dir():
        required = ("core.yaml", "eval_meta_data.csv", "eval_data")
        return [f"CORE evaluation: missing {directory / name}" for name in required
                if not (directory / name).exists()]
    archive = base / "eval_bundle.zip"
    if not archive.is_file():
        return [f"CORE evaluation: missing {directory} or cached {archive}"]
    try:
        with zipfile.ZipFile(archive) as stream:
            names = set(stream.namelist())
    except (OSError, zipfile.BadZipFile) as error:
        return [f"CORE evaluation: invalid cached archive {archive}: {error}"]
    required = ("eval_bundle/core.yaml", "eval_bundle/eval_meta_data.csv")
    issues = [f"CORE evaluation: archive {archive} lacks {name}" for name in required if name not in names]
    if any(PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
           or not (name == "eval_bundle" or name.startswith("eval_bundle/")) for name in names):
        issues.append(f"CORE evaluation: archive {archive} contains an unsafe or unrelated path")
    if not any(name.startswith("eval_bundle/eval_data/") and not name.endswith("/") for name in names):
        issues.append(f"CORE evaluation: archive {archive} lacks eval_bundle/eval_data/")
    return issues


def fa3_repository(capability):
    return "varunneal/flash-attention-3" if capability[0] == 9 else "kernels-community/flash-attn3"


def fa3_selector(repo_id):
    """Use the same release for availability, installation, preflight and loading.

    The locked kernels 0.11 API only installs by revision. Newer clients also
    resolve a major version offline, and require an explicit selector.
    """
    import inspect
    from kernels import install_kernel
    if repo_id == "kernels-community/flash-attn3" and "version" in inspect.signature(install_kernel).parameters:
        return {"version": 1}
    return {"revision": "main"}


def _fa3_cache_issue(repo_id: str) -> str | None:
    """Inspect only the local kernel cache; never ask the Hub whether it exists."""
    try:
        from kernels import install_kernel
        install_kernel(repo_id, **fa3_selector(repo_id), local_files_only=True)
    except Exception as error:
        return f"FA3 kernel {repo_id}: no compatible local cache ({type(error).__name__}: {error})"
    return None


def preflight_offline(*, dataset_paths=(), dataset_splits=("train", "val"),
                      tokenizer_dir: str | Path | None = None, need_token_bytes: bool = False,
                      model_paths=(), task_caches=(), core_eval: bool = False,
                      attention_backend: str | None = None, device_capability: tuple[int, int] | None = None,
                      base_dir: str | Path | None = None) -> list[str]:
    """Return every missing offline dependency requested by the caller.

    ``task_caches`` contains ``(repo_id, subset, split)`` tuples. ``model_paths``
    names the checkpoint files required for the intended use. Auto Attention
    can use SDPA and therefore does not require an external kernel cache.
    Online runs return an empty list and retain normal on-demand downloads.
    """
    if not offline_enabled():
        return []
    configure_offline_environment()
    base = _base_dir(base_dir)
    missing: list[str] = []

    if isinstance(dataset_paths, (str, os.PathLike)):
        dataset_paths = (dataset_paths,)
    if isinstance(model_paths, (str, os.PathLike)):
        model_paths = (model_paths,)
    if dataset_paths:
        from nanochat.dataset import get_parquet_paths
        for directory in dataset_paths:
            path = Path(directory).expanduser()
            if not path.is_dir():
                missing.append(f"dataset: missing directory {path}")
                continue
            for split in dataset_splits:
                try:
                    get_parquet_paths(split, data_dir=[path])
                except (OSError, ValueError) as error:
                    missing.append(f"dataset {path} ({split}): {error}")

    if tokenizer_dir is not None:
        tokenizer = Path(tokenizer_dir).expanduser()
        names = (TOKENIZER_SNAPSHOT_FILENAME, TOKENIZER_BYTES_FILENAME) if need_token_bytes else (TOKENIZER_SNAPSHOT_FILENAME,)
        for name in names:
            if not (tokenizer / name).is_file():
                missing.append(f"tokenizer: missing {tokenizer / name}")

    for path in model_paths:
        model = Path(path).expanduser()
        if not model.is_file() or model.stat().st_size == 0:
            missing.append(f"model checkpoint: missing or empty {model}")

    for repo_id, subset, split in task_caches:
        missing.extend(_task_cache_issues(base, repo_id, subset, split))
    if core_eval:
        missing.extend(_eval_bundle_issues(base))

    if attention_backend == "fa2":
        try:
            installed = importlib.util.find_spec("flash_attn") is not None
        except ValueError:
            installed = False
        if not installed:
            missing.append("FA2 kernel: flash_attn package is not installed")
    elif attention_backend == "fa3":
        if device_capability is None:
            try:
                import torch
                device_capability = torch.cuda.get_device_capability()
            except (AssertionError, RuntimeError) as error:
                missing.append(f"FA3 kernel: CUDA device capability is unavailable ({error})")
        if device_capability is not None:
            repo_id = fa3_repository(device_capability)
            issue = _fa3_cache_issue(repo_id)
            if issue:
                missing.append(issue)
    return missing
