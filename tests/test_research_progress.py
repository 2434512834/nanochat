"""Offline integrity checks for the study queue, without opening external links."""
import json
from pathlib import Path
import shutil

import pytest

from scripts.research_catalog import HEADER, extract
from scripts.research_progress import main


ROOT = Path(__file__).resolve().parents[1] / "research"


def test_workbook_input_rejects_shift_and_formulas(tmp_path):
    xl = pytest.importorskip("openpyxl")
    book = xl.Workbook()
    sheet = book.active
    sheet.append(HEADER)
    for i in range(196):
        sheet.append(["owner", f"name{i}", "date", "text", "type", "kind"])
    sheet["B2"].hyperlink = "https://example.invalid/ignored"
    path = tmp_path / "source.xlsx"
    book.save(path)
    records = extract(path)["records"]
    assert records[0]["links"] == {"B2": "https://example.invalid/ignored"}
    assert records[-1]["row"] == 197
    sheet["A3"] = "=1+1"
    book.save(path)
    with pytest.raises(ValueError, match="Invalid row"):
        extract(path)
    sheet.delete_rows(3)
    book.save(path)
    with pytest.raises(ValueError, match="196"):
        extract(path)


def test_offline_index_preserves_review_and_checks_evidence(tmp_path):
    for name in ("catalog.json", "sources.json"):
        shutil.copyfile(ROOT / name, tmp_path / name)
    projects = tmp_path / "projects"
    projects.mkdir()
    catalog = json.loads((tmp_path / "catalog.json").read_bytes())
    for row in catalog["records"]:
        number = row["id"]
        stage = "深审" if number == 1 else "初筛"
        (projects / f"{number:03}.md").write_text(
            f"# {number:03} · {row['fields'][1]}\n\n"
            f"阶段 {stage} · 处置 A · {row['category']} · 原表第 {row['row']} 行\n\n"
            "## 测试夹具\n\n离线索引测试。\n\n合成记录。\n\n## 验收证据\n\n测试夹具。\n",
            encoding="utf8",
        )
    path = projects / "001.md"
    source = path.read_bytes()
    main(["--root", str(tmp_path)])
    main(["--root", str(tmp_path), "--check"])
    assert path.read_bytes() == source
    path.write_text(path.read_text(encoding="utf8").split("## 验收证据")[0], encoding="utf8")
    with pytest.raises(ValueError, match="verification evidence"):
        main(["--root", str(tmp_path)])
    report = json.loads((tmp_path / "sources.json").read_bytes())
    report["projects"][0]["id"] = 8
    (tmp_path / "sources.json").write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="mapping"):
        main(["--root", str(tmp_path)])
