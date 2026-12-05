"""Prepare nanochat Parquet shards with optional fill-in-the-middle augmentation."""

from collections import Counter

from data.base.prepare_pretrain_data import _argument_parser, _validate_args, convert
from nanochat.model.fim import FIMConfig, apply_fim, rng_for_fim


class FIMTransform:
    def __init__(self, config):
        self.config = config
        self.format_counts = Counter({"PSM": 0, "SPM": 0})
        self.skip_reasons = Counter()
        self.passthrough_documents = 0

    def __call__(self, text, *, split, source, digest):
        if not self.config.enabled:
            return text
        if split == "val" and not self.config.apply_to_val:
            self.passthrough_documents += 1
            return text
        rng = rng_for_fim(seed=self.config.seed, source=source, digest=digest)
        text, metadata = apply_fim(text, rng, self.config)
        if metadata["applied"]:
            self.format_counts[metadata["format"]] += 1
        else:
            self.skip_reasons[metadata["reason"]] += 1
        return text

    def report(self):
        return {
            "fim": {
                **self.config.as_dict(),
                "applied_documents": sum(self.format_counts.values()),
                "skipped_documents": sum(self.skip_reasons.values()),
                "passthrough_documents": self.passthrough_documents,
                "format_counts": dict(self.format_counts),
                "skip_reasons": dict(self.skip_reasons),
            }
        }


def main(argv=None):
    parser = _argument_parser(__doc__)
    parser.add_argument(
        "--fim-rate",
        type=float,
        default=0.0,
        help="probability of applying FIM to eligible train documents",
    )
    parser.add_argument(
        "--fim-spm-rate",
        type=float,
        default=0.5,
        help="probability of suffix-prefix-middle order after FIM is selected",
    )
    parser.add_argument(
        "--fim-seed", type=int, default=42, help="deterministic seed for FIM sampling"
    )
    parser.add_argument(
        "--fim-min-chars",
        type=int,
        default=256,
        help="minimum normalized document characters before FIM can apply",
    )
    parser.add_argument(
        "--fim-min-middle-chars",
        type=int,
        default=16,
        help="minimum sampled middle span characters",
    )
    parser.add_argument(
        "--fim-max-middle-fraction",
        type=float,
        default=0.5,
        help="maximum middle span as a fraction of the document",
    )
    parser.add_argument(
        "--fim-apply-to-val", action="store_true", help="also apply FIM to validation documents"
    )
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        config = FIMConfig(
            rate=args.fim_rate,
            spm_rate=args.fim_spm_rate,
            seed=args.fim_seed,
            min_chars=args.fim_min_chars,
            min_middle_chars=args.fim_min_middle_chars,
            max_middle_fraction=args.fim_max_middle_fraction,
            apply_to_val=args.fim_apply_to_val,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    transform = FIMTransform(config)
    return convert(args, transform=transform, transform_report=transform.report)


if __name__ == "__main__":
    raise SystemExit(main())
