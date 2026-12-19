"""Preview checkpoint references and capacity before any manual cleanup."""

import argparse
import json

from nanochat.checkpoint_retention import plan_checkpoint_retention


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--run-root", required=True,
                        help="scan this whole run for downstream checkpoint references")
    parser.add_argument("--keep-recent", type=int, default=2)
    parser.add_argument("--future-versions", type=int, default=0)
    parser.add_argument("--future-version-bytes", type=int)
    args = parser.parse_args(argv)
    result = plan_checkpoint_retention(
        args.checkpoint_dir, run_root=args.run_root,
        keep_recent=args.keep_recent,
        future_versions=args.future_versions,
        future_version_bytes=args.future_version_bytes,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
