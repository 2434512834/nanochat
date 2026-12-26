"""Rank training documents by reference minus teacher mean token loss."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from nanochat.corpus.difference import select_cpt_data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--train", type=Path, required=True, help="CPT training JSONL with text rows")
    parser.add_argument("--validation", type=Path, action="append", default=[],
                        help="Held-out CPT JSONL for exact text and document identity checks. Repeat for more splits.")
    for role in ("reference", "teacher"):
        parser.add_argument(f"--{role}-dir", type=Path, required=True)
        parser.add_argument(f"--{role}-step", type=int, required=True)
    parser.add_argument("--max-seq-len", type=int, required=True, help="Shared CPT window limit in input tokens")
    parser.add_argument("--keep-ratio", type=float, required=True,
                        help="Keep floor(ratio * document count), with original line order breaking ties")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for selected data and scores")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compute-dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--projection-chunk", type=int, default=128,
                        help="Maximum supervised positions projected at once")
    args = parser.parse_args(argv)
    with redirect_stdout(sys.stderr):
        report = select_cpt_data(
            train=args.train, validation=args.validation,
            reference=(args.reference_dir, args.reference_step), teacher=(args.teacher_dir, args.teacher_step),
            max_seq_len=args.max_seq_len, projection_chunk=args.projection_chunk, keep_ratio=args.keep_ratio,
            output_dir=args.output_dir, device=args.device, compute_dtype=args.compute_dtype)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
