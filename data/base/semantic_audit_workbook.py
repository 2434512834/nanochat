"""Export and validate isolated human review templates."""

from io import BytesIO
import json

import xlsxwriter

from data.base.semantic_audit_inputs import sample_texts
from data.base.semantic_dialogue_audit import VERDICTS
from nanochat.report_artifacts import atomic_write_bytes

TEMPLATE = "nanochat.semantic_review.xlsx.v1"
HEADERS = ("Sample ID", "Source", "File / row", "Dialogue", "Dimension", "Verdict",
           "Reason", "Error category", "Evidence", "Confidence", "Score")


def template_rows(bundle, dimensions):
    for row, text in sample_texts(bundle):
        if len(text) > 32767:
            raise ValueError(f"sample {row['sample_id']} exceeds Excel's cell text limit")
        location = f"{row['file']} / {row['line'] or row['record']}"
        for dimension in dimensions:
            yield (row["sample_id"], row.get("source", row["stratum"].get("source", "")), location, text, dimension)


def export_workbook(output, bundle, fingerprint, reviewer, dimensions):
    target = BytesIO()
    with xlsxwriter.Workbook(target, {"in_memory": True, "strings_to_formulas": False,
                                    "strings_to_urls": False}) as book:
        readme = book.add_worksheet("README")
        readme.set_column(0, 0, 85)
        readme.write(0, 0, "独立审核。逐项选择 pass、flag 或 uncertain。对 flag 和 uncertain 写明理由。")
        readme.write(1, 0, "缺少证据时选择 uncertain。工作簿不包含其他审核者的结论。")
        meta = book.add_worksheet("Audit_Identity")
        meta.write_row(0, 0, (TEMPLATE, fingerprint, reviewer))
        meta.hide()
        meta.protect()
        sheet = book.add_worksheet("Human_Review")
        sheet.freeze_panes(1, 0)
        sheet.protect()
        locked = book.add_format({"text_wrap": True, "valign": "top"})
        editable = book.add_format({"locked": False, "text_wrap": True, "valign": "top"})
        header = book.add_format({"bold": True, "bg_color": "#E7EEF5"})
        for col, width in enumerate((32, 18, 27, 72, 23, 15, 28, 20, 26, 13, 10)):
            sheet.set_column(col, col, width)
        sheet.write_row(0, 0, HEADERS, header)
        for index, row in enumerate(template_rows(bundle, dimensions), 1):
            sheet.set_row(index, 68)
            for column, value in enumerate(row):
                sheet.write_string(index, column, value, locked)
            for column in range(5, len(HEADERS)):
                sheet.write_blank(index, column, None, editable)
            sheet.data_validation(index, 5, index, 5, {"validate": "list", "source": list(VERDICTS),
                                                        "error_type": "stop"})
    atomic_write_bytes(output, target.getvalue())


def import_workbook(data, bundle, fingerprint, reviewer, dimensions):
    from openpyxl import load_workbook

    book = load_workbook(BytesIO(data), read_only=True, data_only=False, keep_links=False)
    try:
        identity = tuple(cell.value for cell in next(book["Audit_Identity"].iter_rows(max_row=1, max_col=3)))
        if identity != (TEMPLATE, fingerprint, reviewer):
            raise ValueError("review workbook template, reviewer or sample identity mismatch")
        sheet = book["Human_Review"]
        rows = iter(sheet.iter_rows())
        if tuple(cell.value for cell in next(rows)) != HEADERS:
            raise ValueError("invalid review workbook header")
        records = {}
        for cells, expected in zip(rows, template_rows(bundle, dimensions), strict=True):
            if len(cells) != len(HEADERS) or any(cell.data_type == "f" for cell in cells):
                raise ValueError("review workbook row contains invalid columns or formulas")
            values = tuple(cell.value for cell in cells)
            if values[:5] != expected:
                raise ValueError("protected review workbook data was changed")
            verdict, reason, category, evidence, confidence, score = values[5:]
            if all(value is None for value in values[5:]):
                continue
            identifier, *_, dimension = expected
            row = records.setdefault(identifier, {"sample_id": identifier, "sample_fingerprint": fingerprint,
                                                   "reviewer_id": reviewer, "checks": {}})
            row["checks"][dimension] = {key: value for key, value in {
                "verdict": verdict, "reason": reason, "error_category": category,
                "evidence": evidence, "confidence": confidence, "score": score,
            }.items() if value is not None}
        return list(records.values())
    finally:
        book.close()


def export_summary(output, report, sample_hash):
    target = BytesIO()
    with xlsxwriter.Workbook(target, {"in_memory": True, "strings_to_formulas": False,
                                    "strings_to_urls": False}) as book:
        title = book.add_format({"bold": True, "bg_color": "#E7EEF5"})

        def table(name, headings, rows):
            sheet = book.add_worksheet(name)
            sheet.freeze_panes(1, 0)
            sheet.set_column(0, len(headings) - 1, 24)
            sheet.write_row(0, 0, headings, title)
            for number, row in enumerate(rows, 1):
                sheet.write_row(number, 0, row)

        table("Overview", ("Field", "Value"), (("Status", report["status"]), ("Sample fingerprint", sample_hash),
                                                 ("Gold scope", report["gold_scope"])))
        table("Strata", ("Stratum", "Dimension", "Coverage", "Decided", "Failures"), (
            (json.dumps({k: v for k, v in layer.items() if k not in {"checks", "agreement"}}, ensure_ascii=False),
             field, row["coverage"], row["decided"], ", ".join(row["failures"]))
            for layer in report["strata"] for field, row in layer["checks"].items()
        ))
        table("Disagreements", ("Sample ID", "Dimension", "Resolved"),
              ((row["sample_id"], row["dimension"], row["resolved"]) for row in report["disputes"]))
        keys = ("gold_examples", "comparable", "not_comparable", "true_positive", "true_negative",
                "false_positive", "false_negative")
        table("Adjudicated Gold", ("Reviewer", "Dimension", *keys),
              ((reviewer, field, *(counts[key] for key in keys))
               for reviewer, dims in report["adjudicated_gold"].items() for field, counts in dims.items()))
    atomic_write_bytes(output, target.getvalue())
