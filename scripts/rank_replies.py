"""Rank supplied complete replies using native chat boundaries. Does not generate choices."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import torch
from nanochat.checkpoint_manager import build_model
from nanochat.engine import Engine


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-dir", required=True, type=Path)
    p.add_argument("--source-step", required=True, type=int)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--prompt", required=True)
    p.add_argument("--choice", action="append", required=True)
    p.add_argument("--require", action="append", default=[], help="Required literal substring")
    p.add_argument("--forbid", action="append", default=[], help="Forbidden literal substring")
    p.add_argument("--max-chars", type=int)
    p.add_argument("--draft", help="Keep this completed reply if it exactly matches an eligible choice")
    p.add_argument("--batch-size", type=int, default=1, help="Larger batches may alter BF16 scores")
    p.add_argument("--projection-chunk", type=int, default=128)
    p.add_argument("--reuse-prefix", action="store_true",
                   help="Share prompt prefill within one call. Low-precision scores can differ.")
    p.add_argument("--share-answer-prefix", action="store_true",
                   help="Share prompt, common answer tokens and next-token scores. Near ties may change.")
    p.add_argument("--length-power", type=float, default=0.)
    p.add_argument("--min-margin", type=float, default=0.)
    a = p.parse_args(argv)
    if a.max_chars is not None and a.max_chars < 1 or any(not s.strip() for s in a.require+a.forbid):
        p.error("Supply a positive character cap and nonblank literal constraints")

    def allowed(text):
        return ((a.max_chars is None or len(text) <= a.max_chars)
                and all(s in text for s in a.require) and not any(s in text for s in a.forbid))

    with redirect_stdout(sys.stderr):
        net, tok, meta = build_model(a.source_dir, a.source_step, torch.device(a.device), "eval",
                                     attention_backend="sdpa")
        result = Engine(net, tok).rank_replies(a.prompt, a.choice, check=allowed, draft=a.draft,
                                               length_power=a.length_power, min_margin=a.min_margin,
                                               batch_size=a.batch_size, projection_chunk=a.projection_chunk,
                                               reuse_prefix=a.reuse_prefix, share_answer_prefix=a.share_answer_prefix)
    print(json.dumps(dict(checkpoint=meta["checkpoint_id"], **result), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
