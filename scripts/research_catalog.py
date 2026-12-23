"""Read the local study workbook as data. Never follow hyperlinks or evaluate cells."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

HEADER = ["厂商名称", "项目名称", "发布时间", "项目说明", "类型", "开源类型"]
# Primary comparison axis. Repeated model versions intentionally retain separate IDs.
GROUPS = {
    "检索与表示": {56, 57, 58, 59, 60, 64, 66, 67, 68, 69, 70, 71, 72, 73, 151},
    "架构研究": {22, 23, 24, 25, 28, 50, 51, 52, 53, 102, 134},
    "数据与配方": {13, 31, 37, 42, 80, 86, 87, 118, 123, 126, 145, 146, 160},
    "偏好与强化": {18, 63, 65, 76, 77, 78, 81, 85, 88, 89, 90, 91, 93, 105, 106,
                   107, 108, 109, 112, 117, 128, 129, 132, 136, 137, 138, 144},
    "蒸馏": {110, 111},
    "微调与指令": {19, 20, 27, 35, 47, 49, 74, 82, 83, 92, 100, 101, 103, 104, 113, 114,
                  115, 119, 127, 140, 142, 143, 149, 150, 152, 153, 157, 159},
    "训练框架": {6, 7, 8, 9, 10, 14, 15, 16, 17, 21, 26, 43, 48, 54, 55, 75, 84, 95,
                96, 97, 98, 116, 130, 131, 141, 147, 154, 155, 158, 161},
    "版本与开放范围": set(range(164, 197)) | {11, 32, 33, 34, 36, 38, 44, 61, 62, 133, 135, 148},
}


def extract(path):
    from openpyxl import load_workbook
    content = path.read_bytes()
    workbook = load_workbook(BytesIO(content), data_only=False, keep_links=False)
    records = []
    sheets = []
    for sheet in workbook:
        cells = list(sheet.rows)
        if not cells or [c.value for c in cells[0]] != HEADER:
            raise ValueError(f"Unexpected header in {sheet.title}")
        sheets.append(dict(name=sheet.title, columns=HEADER, rows=len(cells) - 1))
        for row in cells[1:]:
            if any(c.data_type == "f" for c in row) or not row[1].value:
                raise ValueError(f"Invalid row {sheet.title}!{row[0].row}")
            i = len(records) + 1
            category = next((c for c, ids in GROUPS.items() if i in ids), "预训练与模型")
            records.append(dict(id=i, sheet=sheet.title, row=row[0].row, fields=[c.value for c in row],
                                links={c.coordinate: c.hyperlink.target or c.hyperlink.location
                                       for c in row if c.hyperlink}, category=category))
    if len(records) != 196:
        raise ValueError("Study IDs require all 196 rows in the original order")
    return dict(sha256=sha256(content).hexdigest(), sheets=sheets, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xlsx", type=Path)
    parser.add_argument("--output", type=Path, default=Path("research/catalog.json"))
    args = parser.parse_args()
    report = extract(args.xlsx)
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf8")) != report:
            parser.error("different workbook or classification, use a new --output and reconcile IDs")
    else:
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    print(report["sha256"], Counter(r["category"] for r in report["records"]))


if __name__ == "__main__":
    main()
