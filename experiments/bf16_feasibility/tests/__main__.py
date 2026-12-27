"""Run the CUDA precision suite and serialize its actual unittest counters."""

import argparse
import json
from pathlib import Path
import unittest

from . import test_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_precision)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    args.receipt.write_text(json.dumps({
        "tests_run": result.testsRun,
        "skipped": len(result.skipped),
        "failures": len(result.failures),
        "errors": len(result.errors),
    }), encoding="utf-8")
    if not result.wasSuccessful() or not result.testsRun or result.skipped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
