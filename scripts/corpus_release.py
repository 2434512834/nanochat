"""发布小型审核语料，或按外部固定的 SHA256 核验实际 BASE 加载路径。"""

import argparse
import json
from pathlib import Path

from data.parquet.quality import sha256_file
from nanochat.corpus.release import release, verify_release
from nanochat.training_routes.admission import parse_training_row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", nargs="+", type=Path)
    p.add_argument("--val", nargs="+", type=Path)
    p.add_argument("--quotas", type=parse_training_row)
    p.add_argument("--verify", metavar="RELEASE_SHA256")
    args = p.parse_args()
    if args.verify is not None:
        if any(x is not None for x in (args.train, args.val, args.quotas)):
            p.error("Verification uses only the pinned manifest")
        digest = args.verify
    else:
        if not args.train or not args.val:
            p.error("Provide --train and --val or --verify")
        release(args.train, args.val, args.out, quotas=args.quotas)
        digest = sha256_file(args.out / "release.json")
    print(
        json.dumps(
            dict(sha256=digest, **verify_release(args.out, digest)), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
