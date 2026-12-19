"""Install a reviewed Linux build tree in the operator's content-addressed store."""
import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from filelock import FileLock
from nanochat.agent.repository import bundle_digest


def install(source, store):
    source = source.resolve(strict=True)
    store = store.resolve()
    if not source.is_dir() or store.is_relative_to(source) or not any(source.iterdir()):
        raise ValueError("Choose a nonempty curated source outside the output store")
    key = bundle_digest(source)
    store.mkdir(parents=True, exist_ok=True)
    target = store/key
    with FileLock(str(store/(key+".lock")),timeout=120):
        if target.is_symlink():
            raise ValueError("Invalid bundle destination")
        if target.exists():
            if not target.is_dir() or bundle_digest(target) != key:
                raise ValueError("Previously installed bundle changed")
            return key
        with TemporaryDirectory(dir=store) as tmp:
            staged = Path(tmp)/"tree"
            shutil.copytree(source, staged, symlinks=True)
            if bundle_digest(staged) != key:
                raise ValueError("Staged content or execution permissions differ")
            staged.rename(target)
    return key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    args = parser.parse_args()
    print(install(args.source,Path(os.environ["NANOCHAT_BUILD_BUNDLES"])))

