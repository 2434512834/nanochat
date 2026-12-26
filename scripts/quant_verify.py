"""Recheck a converted model using only a portable copy and a fresh process."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--artifact", required=True, type=Path)
    p.add_argument("--conversion", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--prompt", default="你好，请介绍一下自己。")
    args = p.parse_args()
    expected = json.loads(args.conversion.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        directory = root / "model"
        shutil.copytree(args.artifact, directory, symlinks=True)
        manifest = directory / "manifest.json"
        if (
            manifest.is_symlink()
            or hashlib.sha256(manifest.read_bytes()).hexdigest() != expected["manifest"]
        ):
            raise ValueError("Unpaired conversion")
        env = dict(
            os.environ,
            HOME=tmp,
            XDG_CACHE_HOME=str(root / ".cache"),
            NANOCHAT_BASE_DIR=str(root / "empty"),
            PYTHONPATH=str(Path(__file__).resolve().parents[1])
            + os.pathsep
            + os.getenv("PYTHONPATH", ""),
        )
        code = """import runpy,sys,socket
attempts=[]
def audit(event,args):
    if event in ('socket.connect','socket.sendto') and args[0].family in (socket.AF_INET,socket.AF_INET6):
        attempts.append(event)
        raise RuntimeError("External network disabled")
sys.addaudithook(audit)
runpy.run_module('scripts.quantize',run_name='__main__')
if attempts: raise RuntimeError(attempts)
"""
        subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                "verify",
                "--expected",
                expected["manifest"],
                "--artifact",
                str(directory),
                "--report",
                str(root / "result.json"),
                "--steps",
                str(len(expected["tokens"])),
                "--device",
                args.device,
                "--prompt",
                args.prompt,
            ],
            cwd=root,
            env=env,
            check=True,
        )
        result = json.loads((root / "result.json").read_bytes())
        for key in (
            "config",
            "source",
            "size",
            "tokens",
            "logits_sha256",
            "backends",
            "file_bytes",
        ):
            if expected[key] != result[key]:
                raise ValueError("Reload mismatch: " + key)
        with args.report.open("x") as f:
            json.dump(
                dict(
                    exact=True,
                    manifest=expected["manifest"],
                    ip_attempts=0,
                    result=result,
                ),
                f,
                allow_nan=False,
            )


if __name__ == "__main__":
    main()
