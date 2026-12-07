import json
import os
import random
from pathlib import Path

import pytest
from reference_bpe import recount_merges

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN


def test_weighted_bpe_merge_ranks_against_full_recount(tmp_path):
    native = pytest.importorskip("rustbpe").Tokenizer()
    native.train_from_iterator(iter(["aa"]), 257, pattern=SPLIT_PATTERN)
    rng = random.Random(42)
    failures = []
    for case in range(1_000):
        documents = [
            "aaaaaaaa abababab abcabcabc aaabaaa aabaabaa 123123123 中文中文 🙂🙂",
            "展\U00032E3D+",
        ]
        for _ in range(rng.randrange(1, 12)):
            text = "".join(rng.choices("abc 中文ABC123🙂!?\n", k=rng.randrange(1, 40)))
            documents.extend([text] * rng.randrange(1, 6))
        pieces = [piece.encode() for text in documents for piece in native.pretokenize(text)]
        expected = list(recount_merges(pieces, rng.randrange(1, 32)))
        native.train_from_iterator(iter(documents), 256 + len(expected), buffer_size=16, pattern=SPLIT_PATTERN)
        actual = sorted(dict(native.get_mergeable_ranks()).items(), key=lambda item: item[1])[256:]
        if actual != expected:
            failures.append({
                "case": case, "documents": documents,
                "expected": [(piece.hex(), rank) for piece, rank in expected],
                "actual": [(piece.hex(), rank) for piece, rank in actual],
            })
            break
    path = Path(os.environ.get("TOKENIZER_AUDIT_REPORT_DIR", tmp_path))
    path.mkdir(parents=True, exist_ok=True)
    (path / "bpe_differential_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    assert not failures, failures
