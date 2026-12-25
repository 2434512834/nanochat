from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.catalog_specialists import publish
from scripts.corpus_inventory import _dialogue_hits, _specialists, compact


def test_later_questions_and_normalization_without_case_folding(tmp_path):
    path = tmp_path / "questions.parquet"
    pq.write_table(pa.table({"turns": [["a", "b", "Ａ B", "answer", "tail"], ["ab", "AB"]]}), path)
    assert _dialogue_hits((path, {compact("AB")})) == 1
    assert _dialogue_hits((path, {"b", "tail", "answer"})) == 0


def test_inventory_rejects_modified_specialist_data(tmp_path):
    folder = tmp_path / "specialists"
    meta = publish(Path(__file__).resolve().parents[1], folder)
    rows, train, held = _specialists(tmp_path)
    assert not train & held and sum(row[3] for row in rows) == meta["records"]
    (folder / "continual/code/train.jsonl").write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        _specialists(tmp_path)
