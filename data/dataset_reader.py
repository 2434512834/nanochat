"""Read local corpus files as source records and training text."""

import codecs
import io
import re
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from .data_auditor.data_reader.readers import ReaderItem
from .data_auditor.data_reader.readers.csv_reader import read_csv
from .data_auditor.data_reader.readers.json_reader import read_json
from .data_auditor.data_reader.readers.jsonl_reader import read_jsonl
from .data_auditor.data_reader.readers.parquet_reader import read_parquet
from .data_auditor.data_reader.readers.txt_reader import read_txt


SUPPORTED_FORMATS = frozenset({"csv", "tsv", "json", "jsonl", "ndjson", "txt", "parquet", "xlsx", "xls"})
_SURROGATES = re.compile(r"[\ud800-\udfff]")


@dataclass(frozen=True)
class DatasetRecord:
    """One decoded record, including its source position and any read error."""

    path: Path
    position: int | None
    raw: Any = None
    text: str | None = None
    error: str | None = None
    fatal: bool = False
    turns: list[str] | tuple[str, ...] | None = None


def detect_format(path: str | Path, explicit: str | None = None) -> str:
    """Resolve a configured format or a recognized filename extension."""
    if explicit is not None and not isinstance(explicit, str):
        raise ValueError("format must be a string")
    source_format = explicit.lower() if explicit is not None else "auto"
    if source_format == "auto":
        source_format = Path(path).suffix[1:].lower()
    if source_format not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported dataset format for {path}: {source_format or '(none)'}")
    return "jsonl" if source_format == "ndjson" else source_format


def iter_records(path: str | Path, options: Mapping[str, Any] | None = None) -> Iterator[DatasetRecord]:
    """Stream one local file. Recoverable errors are emitted at their positions."""
    path = Path(path)
    options = dict(options or {})
    source_format = detect_format(path, options.get("format"))
    if source_format == "txt" and options.get("text_mode") == "full":
        options["text_mode"] = "file"
    text_fields = _text_fields(options)
    record_type = options.get("record_type", "text")
    if record_type not in ("text", "dialogue_turns"):
        raise ValueError("record_type must be text or dialogue_turns")
    if record_type == "dialogue_turns" and len(text_fields) != 1:
        raise ValueError("dialogue_turns requires a single text_field when the turns are inside an object")

    try:
        with closing(_read_file(path, source_format, options)) as items:
            for item in items:
                if item.error is not None:
                    fatal = item.position is None or source_format == "parquet"
                    if source_format == "json" and item.error != "JSON record contains a duplicate object key":
                        fatal = True
                    yield DatasetRecord(path, item.position, item.raw, error=item.error, fatal=fatal)
                    continue
                raw = item.raw
                if source_format == "txt" and options.get("text_mode", "line") == "line":
                    raw = raw.rstrip("\r\n")
                try:
                    text, turns = _normalize_record(raw, text_fields, record_type)
                except ValueError as exc:
                    yield DatasetRecord(path, item.position, item.raw, error=str(exc))
                else:
                    yield DatasetRecord(path, item.position, item.raw, text=text, turns=turns)
    except (OSError, UnicodeError) as exc:
        yield DatasetRecord(path, None, error=f"Could not read dataset file: {exc}", fatal=True)


def _read_file(path, source_format, options):
    if source_format == "parquet":
        batch_size = options.get("batch_size", 1024)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        yield from read_parquet(path, options, batch_size)
        return
    if source_format in ("xlsx", "xls"):
        yield from _read_excel(path, source_format, options)
        return

    with path.open("rb") as binary:
        encoding = _select_encoding(binary, options.get("encoding", "utf-8-sig"))
        with io.TextIOWrapper(binary, encoding=encoding, errors="surrogateescape", newline="") as stream:
            if source_format in ("csv", "tsv"):
                options.setdefault("delimiter", "\t" if source_format == "tsv" else ",")
                yield from read_csv(stream, options)
            elif source_format == "json":
                yield from read_json(stream, options)
            elif source_format == "jsonl":
                yield from read_jsonl(stream)
            else:
                yield from read_txt(stream, options)


def _select_encoding(binary, encoding):
    if not isinstance(encoding, str) or not encoding:
        raise ValueError("encoding must be a text codec or auto")
    if encoding.lower() == "auto":
        prefix = binary.peek(4)
        if prefix.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            return "utf-32"
        if prefix.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return "utf-16"
        return "utf-8-sig"
    try:
        with io.TextIOWrapper(io.BytesIO(), encoding=encoding) as stream:
            return "utf-8-sig" if codecs.lookup(stream.encoding).name == "utf-8" else stream.encoding
    except LookupError:
        raise ValueError(f"Unknown text encoding: {encoding}") from None


def _text_fields(options):
    if "text_columns" not in options:
        field = options.get("text_field", "text")
        if not isinstance(field, str) or not field.strip():
            raise ValueError("text_field must be a non-empty string")
        return (field,)
    if "text_field" in options:
        raise ValueError("Choose one of text_field and text_columns")
    fields = options["text_columns"]
    if not _valid_names(fields):
        raise ValueError("text_columns must contain distinct, non-empty field names")
    return fields


def _valid_names(names):
    return (
        isinstance(names, (list, tuple)) and bool(names)
        and all(isinstance(name, str) and name.strip() for name in names)
        and len(set(names)) == len(names)
    )


def _field(raw, field):
    if field in raw:
        return raw[field]
    for part in field.split("."):
        if not isinstance(raw, Mapping) or part not in raw:
            raise ValueError(f"Missing text field: {field}")
        raw = raw[part]
    return raw


def _normalize_record(raw, fields, record_type):
    turns = None
    if record_type == "dialogue_turns":
        turns = _field(raw, fields[0]) if isinstance(raw, Mapping) else raw
        if not isinstance(turns, (list, tuple)) or not all(isinstance(turn, str) for turn in turns):
            raise ValueError("Dialogue turns must be a list of strings")
        text = "\n".join(turns)
    elif isinstance(raw, Mapping):
        parts = [_field(raw, field) for field in fields]
        if any(part is not None and not isinstance(part, str) for part in parts):
            raise ValueError("Text fields must contain strings")
        text = "\n".join(part for part in parts if part is not None and part.strip())
    elif isinstance(raw, str):
        text = raw
    else:
        raise ValueError("Expected text or a record containing text fields")
    if not text.strip():
        raise ValueError("Record has no non-empty text")
    if _SURROGATES.search(text):
        raise ValueError("Text contains invalid Unicode characters")
    return text, turns


def _select_sheet(names, selector):
    if type(selector) is int and 0 <= selector < len(names):
        return names[selector]
    if isinstance(selector, str) and selector in names:
        return selector
    raise ValueError(f"Excel sheet does not exist: {selector!r}")


def _read_excel(path, source_format, options):
    selector = options.get("sheet", 0)
    if type(selector) is not int and not isinstance(selector, str):
        raise ValueError("sheet must be a name or a zero-based sheet index")
    has_header = options.get("has_header", True)
    columns = options.get("column_names")
    if type(has_header) is not bool:
        raise ValueError("has_header must be a boolean")
    if columns is not None and not _valid_names(columns):
        raise ValueError("column_names must contain distinct, non-empty strings")
    if not has_header and columns is None:
        raise ValueError("column_names are required for Excel sheets without a header")

    if source_format == "xlsx":
        from openpyxl import load_workbook
        from openpyxl.utils.exceptions import InvalidFileException

        try:
            with path.open("rb") as stream:
                workbook = load_workbook(stream, read_only=True, data_only=True)
                try:
                    name = _select_sheet(workbook.sheetnames, selector)
                    rows = workbook[name].iter_rows(values_only=True)
                    yield from _excel_items(rows, has_header, columns)
                finally:
                    workbook.close()
        except (BadZipFile, InvalidFileException, ParseError, KeyError, ValueError) as exc:
            yield ReaderItem(None, error=f"Could not read Excel workbook: {exc}")
    else:
        import xlrd

        try:
            with xlrd.open_workbook(path, on_demand=True) as workbook:
                name = _select_sheet(workbook.sheet_names(), selector)
                sheet = workbook.sheet_by_name(name)
                rows = (_xls_values(sheet.row(index), workbook.datemode) for index in range(sheet.nrows))
                yield from _excel_items(rows, has_header, columns)
        except (xlrd.XLRDError, ValueError) as exc:
            yield ReaderItem(None, error=f"Could not read Excel workbook: {exc}")


def _xls_values(row, datemode):
    import xlrd

    values = []
    for cell in row:
        if cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
            value = None
        elif cell.ctype == xlrd.XL_CELL_DATE:
            value = xlrd.xldate_as_datetime(cell.value, datemode)
        elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
            value = bool(cell.value)
        elif cell.ctype == xlrd.XL_CELL_ERROR:
            value = xlrd.error_text_from_code.get(cell.value, cell.value)
        else:
            value = cell.value
        values.append(value)
    return values


def _excel_items(rows, has_header, columns):
    rows = iter(rows)
    if has_header:
        header = next(rows, None)
        if header is None:
            return
        header = ["" if value is None else str(value) for value in header]
        while header and not header[-1].strip():
            header.pop()
        if columns is None:
            if not _valid_names(header):
                yield ReaderItem(None, error="Excel header contains an empty or duplicate column name")
                return
            columns = header
        elif len(header) != len(columns):
            yield ReaderItem(None, error="Excel header column count does not match column_names")
            return
    width = len(columns)
    for position, row in enumerate(rows, start=2 if has_header else 1):
        if any(value is not None for value in row[width:]):
            yield ReaderItem(position, list(row), "Excel row has data outside the configured columns")
            continue
        values = list(row[:width])
        values.extend([None] * (width - len(values)))
        yield ReaderItem(position, dict(zip(columns, values)))
