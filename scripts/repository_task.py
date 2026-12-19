"""Package reviewed UTF-8 sources and replay a trusted repair task in Linux."""
import argparse
import json
from pathlib import Path

from nanochat.agent.session import verify_actions
from nanochat.agent.tools import check_files, path


def package(root, spec):
    root = root.resolve(strict=True)
    files = {}
    for key in spec["include"]:
        source = root
        for part in Path(path(key)).parts:
            source /= part
            if source.is_symlink() or part == ".git" or part.startswith(".env"):
                raise ValueError(f"Unsafe repository entry {key}")
        if not source.is_file() or source.stat().st_size > 524288:
            raise ValueError(f"Invalid source {key}")
        files[key] = source.read_bytes().decode("utf8")
        if "\0" in files[key]:
            raise ValueError(f"Binary file {key}")
        check_files(files, repository=True)
    env = dict(spec["environment"], files=files, interactive=True)
    if "repo_test" not in env["tools"] or not verify_actions(spec["actions"], env):
        raise ValueError("Reference repair did not pass verification")
    return dict(prompt=spec["prompt"], verifier="agent", environment=env,
                answer=json.dumps(spec["actions"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "spec", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--git-ref", help="Package a committed tree in NANOCHAT_BUILD_BUNDLES")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_bytes())
    if args.git_ref:
        from nanochat.agent.snapshot import package_git
        row = package_git(args.root, spec, args.git_ref)
    else:
        row = package(args.root, spec)
    with args.output.open("x", encoding="utf8") as stream:
        print(json.dumps(row, ensure_ascii=False), file=stream)

