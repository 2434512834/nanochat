"""Export, authenticate and serve an immutable native checkpoint package."""

import argparse
import json
import os
import shutil
import sys
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

from nanochat.fingerprints import (
    canonical_json_sha256, file_snapshot_identity, strict_json_loads,
)
from nanochat.report_artifacts import atomic_write_json
from nanochat.runtime.checkpoint_release import authenticate_release_checkpoint

SCHEMA = "nanochat.native_deployment.v1"


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"package contains a symbolic link: {path}")
        if path.is_dir() or path == root / "manifest.json":
            continue
        identity = file_snapshot_identity(path)
        files[path.relative_to(root).as_posix()] = {key: identity[key] for key in ("bytes", "sha256")}
    return files


def verify_inventory(root):
    manifest_path = root / "manifest.json"
    if root.is_symlink() or manifest_path.is_symlink():
        raise ValueError("package and manifest must not be symbolic links")
    manifest = strict_json_loads(manifest_path.read_bytes(), source=manifest_path)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported native package schema")
    body = {key: value for key, value in manifest.items() if key != "fingerprint"}
    if canonical_json_sha256(body) != manifest.get("fingerprint") or inventory(root) != manifest.get("files"):
        raise ValueError("package manifest or file inventory differs")
    return manifest


def verify(root):
    manifest = verify_inventory(root)
    reference, fingerprint = authenticate_release_checkpoint(manifest["checkpoint"], root)
    if fingerprint != manifest.get("tokenizer_fingerprint"):
        raise ValueError("checkpoint and package tokenizer identities differ")
    from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

    tokenizer, _ = load_tokenizer_from_dir(root / "tokenizer")
    if tokenizer.semantic_fingerprint != fingerprint:
        raise ValueError("packaged tokenizer differs from checkpoint metadata")
    return {**manifest, "checkpoint": reference}


def export(source_root, reference, destination):
    from nanochat.runtime.checkpoint_manager import (
        checkpoint_family_directory, resolve_checkpoint_artifact_paths,
    )
    from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir, resolve_tokenizer_dir

    if destination.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("deployment packages must be stored outside the source tree")
    reference, fingerprint = authenticate_release_checkpoint(reference, source_root)
    tag_directory = checkpoint_family_directory(reference["source"], reference["model_tag"],
                                                base_dir=source_root)
    model, meta, _ = resolve_checkpoint_artifact_paths(tag_directory, reference["step"])
    tokenizer, _ = load_tokenizer_from_dir(resolve_tokenizer_dir(source_root))
    if tokenizer.semantic_fingerprint != fingerprint:
        raise ValueError("source tokenizer does not match the checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(destination.name + ".publish.lock")
    lock.mkdir()
    try:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        with TemporaryDirectory(dir=destination.parent, prefix=".native-package-") as work:
            root = Path(work) / "package"
            model_dir = root / Path(tag_directory).relative_to(source_root)
            model_dir.mkdir(parents=True)
            for path in (Path(model), Path(meta)):
                shutil.copyfile(path, model_dir / path.name)
            token_dir = root / "tokenizer"
            token_dir.mkdir()
            for name in tokenizer.sidecar_identity["files"]:
                shutil.copyfile(Path(tokenizer.artifact_dir) / name, token_dir / name)
            manifest = {"schema": SCHEMA, "checkpoint": reference, "tokenizer_fingerprint": fingerprint,
                        "weights": "native_checkpoint", "files": inventory(root)}
            atomic_write_json(root / "manifest.json", {
                **manifest, "fingerprint": canonical_json_sha256(manifest),
            }, pretty=True)
            verify(root)
            root.rename(destination)
    finally:
        lock.rmdir()


def healthcheck(manifest, port):
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        payload = response.read(65537)
        if response.status != 200 or len(payload) > 65536:
            raise ValueError(f"incompatible health response (HTTP {response.status})")
    finally:
        connection.close()
    health = strict_json_loads(payload, source="HTTP /health")
    reference = manifest["checkpoint"]
    expected = {key: reference[key] for key in ("source", "model_tag", "step", "checkpoint_sha256")}
    expected.update(ok=True, tokenizer_fingerprint=manifest["tokenizer_fingerprint"])
    if not isinstance(health, dict) or any(health.get(key) != value for key, value in expected.items()):
        raise ValueError("HTTP service is not serving the expected package identity")
    return health


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("export")
    build.add_argument("--base-dir", type=Path, required=True)
    build.add_argument("--checkpoint-reference", type=Path)
    build.add_argument("--source", choices=["base", "mid", "sft", "dpo", "rl"])
    build.add_argument("--model-tag")
    build.add_argument("--step", type=int)
    for name in ("export", "inspect", "validate", "serve", "healthcheck"):
        sub = build if name == "export" else commands.add_parser(name)
        sub.add_argument("--package", type=Path, required=True)
        if name in {"validate", "serve"}:
            sub.add_argument("--device-type", choices=["cpu", "cuda"], required=True)
        if name == "validate":
            sub.add_argument("--report", type=Path)
        if name in {"serve", "healthcheck"}:
            sub.add_argument("--port", type=int, default=8000)
        if name == "serve":
            sub.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()
    if getattr(args, "device_type", None) == "cpu":
        os.environ["NANOCHAT_DTYPE"] = "float32"
    root = args.package.absolute()
    if args.command == "export":
        explicit = (args.source, args.model_tag, args.step)
        if args.checkpoint_reference and not any(value is not None for value in explicit):
            reference = strict_json_loads(args.checkpoint_reference.read_bytes(),
                                          source=args.checkpoint_reference)
        elif not args.checkpoint_reference and all(value is not None for value in explicit):
            from nanochat.runtime.checkpoint_manager import (
                checkpoint_family_directory, resolve_checkpoint_artifact_paths,
            )

            folder = checkpoint_family_directory(args.source, args.model_tag, base_dir=args.base_dir)
            model_path, _, _ = resolve_checkpoint_artifact_paths(folder, args.step)
            reference = {"source": args.source, "model_tag": args.model_tag, "step": args.step,
                         "checkpoint_sha256": file_snapshot_identity(model_path)["sha256"]}
        else:
            parser.error("specify a checkpoint reference or all of --source, --model-tag and --step")
        export(args.base_dir.resolve(), reference, root)
        return 0
    manifest = verify(root)
    if args.command == "healthcheck":
        print(json.dumps(healthcheck(manifest, args.port), ensure_ascii=False, indent=2))
        return 0
    reference = manifest["checkpoint"]
    if args.command in {"serve", "validate"}:
        # A package has one verified tokenizer in its canonical tokenizer/ slot.
        os.environ["NANOCHAT_BASE_DIR"] = str(root)
        os.environ.pop("NANOCHAT_TOKENIZER_TYPE", None)
    if args.command == "serve":
        argv = [sys.executable, "-m", "chat.serve_http",
                "--source", reference["source"], "--model-tag", reference["model_tag"],
                "--step", str(reference["step"]), "--device-type", args.device_type,
                "--host", "127.0.0.1", "--port", str(args.port), "--max-tokens", str(args.max_tokens),
                "--max-client-max-tokens", str(args.max_tokens), "--summary-compression-tokens", "0"]
        os.execve(sys.executable, argv, os.environ)
    if args.command == "validate":
        from chat.chat import load_chat_session
        from chat.deployment_probe import validate_prefill_decode

        session, _ = load_chat_session(reference["source"], reference["model_tag"],
                                       reference["step"], args.device_type)
        if not validate_prefill_decode(session.engine.model, session.tokenizer):
            raise ValueError("deployment context is too short for cached decoding")
        list(session.stream_messages([{"role": "user", "content": "你好"}],
                                     max_tokens=3, temperature=0.0))
        report = {"schema": "nanochat.native_deployment_validation.v1",
                  "package_fingerprint": manifest["fingerprint"], "checkpoint": reference,
                  "device": args.device_type, "prefill": "passed", "cached_decode": "passed",
                  "generation_smoke": "passed"}
        if args.report:
            if args.report.resolve().is_relative_to(root.resolve()):
                parser.error("validation report must be outside the immutable package")
            atomic_write_json(args.report, report, pretty=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
