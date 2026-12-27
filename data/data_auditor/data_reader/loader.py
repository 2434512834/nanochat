"""Dispatch configured files and attach provenance to each reader item."""

import codecs
import io
import os
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping

from .readers.csv_reader import read_csv
from .readers.code_reader import read_code
from .readers.json_reader import read_json
from .readers.jsonl_reader import jsonl_decode_errors, read_jsonl
from .readers.parquet_reader import read_parquet
from .readers.txt_reader import read_txt
from .schemas import SourceRecord

_TEXT_READERS = {
    'json': read_json,
    'jsonl': lambda stream, source: read_jsonl(stream),
    'ndjson': lambda stream, source: read_jsonl(stream),
    'txt': read_txt,
    'csv': read_csv,
    'tsv': lambda stream, source: read_csv(stream, {'delimiter': '\t', **source}),
    'code': read_code,
}
SUPPORTED_FORMATS = frozenset((*_TEXT_READERS, 'parquet'))
_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF32_LE, 'utf-32', 'utf-32-le'),
    (codecs.BOM_UTF32_BE, 'utf-32', 'utf-32-be'),
    (codecs.BOM_UTF8, 'utf-8-sig', 'utf-8'),
    (codecs.BOM_UTF16_LE, 'utf-16', 'utf-16-le'),
    (codecs.BOM_UTF16_BE, 'utf-16', 'utf-16-be'),
)


class SourcePathConflict(ValueError):
    """An input path aliases a file reserved for audit output."""


def iter_records(
    source: Mapping[str, Any],
    *,
    base_dir: Path,
    batch_size: int | None = None,
    protected_paths: Collection[Path] = (),
    on_file: Callable[[Path, Mapping[str, Any]], None] | None = None,
) -> Iterator[SourceRecord]:
    """Read one source, emitting explicit errors where a file or record failed."""
    source_id = source.get('source_id')
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError('source_id must be a non-empty string')
    source_format = source.get('format')
    if not isinstance(source_format, str) or source_format.lower() not in SUPPORTED_FORMATS:
        raise ValueError(f"format must be one of {', '.join(sorted(SUPPORTED_FORMATS))}")
    source_format = source_format.lower()

    path_setting = source.get('path')
    if not isinstance(path_setting, (str, Path)) or not path_setting:
        raise ValueError('path is required for each source')
    path = _resolve(Path(base_dir) / path_setting)
    if any(path.is_relative_to(output) for output in protected_paths):
        raise SourcePathConflict(f'Source file is an audit output: {path}')
    if batch_size is None:
        batch_size = source.get('batch_size', 1024)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    encoding = _encoding_option(source) if source_format != 'parquet' else None

    for source_file in _source_paths(path, source_format, source_extensions(source)):
        if protected_paths:
            resolved = _resolve(source_file)
            if any(resolved.is_relative_to(output) for output in protected_paths):
                raise SourcePathConflict(f'Source file is an audit output: {source_file}')
        metadata: dict[str, Any] = {}
        try:
            if encoding is None:
                if on_file is not None:
                    on_file(source_file, metadata)
                with closing(read_parquet(source_file, source, batch_size)) as items:
                    for item in items:
                        yield SourceRecord(source_id, str(source_file), item.position, item.raw, item.error)
            else:
                with source_file.open('rb') as binary:
                    metadata = _encoding_metadata(binary, encoding, source_format)
                    if on_file is not None:
                        on_file(source_file, metadata)
                    lines = source_format in ('jsonl', 'ndjson') or source_format == 'json' and source.get('json_layout') == 'lines'
                    errors = jsonl_decode_errors(metadata['encoding']) if lines else 'surrogateescape'
                    with io.TextIOWrapper(binary, encoding=metadata['encoding'], errors=errors, newline='') as stream:
                        with closing(_TEXT_READERS[source_format](stream, source)) as items:
                            for item in items:
                                yield SourceRecord(
                                    source_id, str(source_file), item.position, item.raw, item.error, metadata,
                                    item.error_scope,
                                )
        except UnicodeError:
            yield SourceRecord(source_id, str(source_file), None, read_error='Invalid text encoding',
                               metadata=metadata, read_error_scope='document')
        except OSError:
            yield SourceRecord(source_id, str(source_file), None, read_error='Could not read source file', metadata=metadata)


def _resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except RuntimeError as error:
        raise ValueError(f'Cannot resolve source path: {path}') from error


def source_extensions(source: Mapping[str, Any]) -> frozenset[str]:
    if source.get('format', '').lower() != 'code':
        return frozenset(('.' + source['format'].lower(),))
    extensions = source.get('extensions')
    if extensions is None:
        return frozenset()
    if not isinstance(extensions, list) or not extensions or any(
        not isinstance(item, str) or not item.startswith('.') or not item[1:].isascii()
        or not item[1:].isalnum() for item in extensions
    ):
        raise ValueError('code extensions must be a non-empty list such as [".py", ".js"]')
    return frozenset(item.lower() for item in extensions)


def _source_paths(path: Path, source_format: str, extensions: frozenset[str]) -> Iterator[Path]:
    if path.is_file():
        if extensions and path.suffix.lower() not in extensions:
            raise ValueError(f'File extension does not match format {source_format}: {path}')
        yield path
        return
    if not path.is_dir():
        raise FileNotFoundError(f'Source file or directory does not exist: {path}')
    if not extensions:
        raise ValueError('extensions must be specified when auditing a code directory')

    found = False
    for directory, subdirectories, files in os.walk(path, onerror=_raise_walk_error):
        subdirectories.sort()
        for name in sorted(files):
            candidate = Path(directory) / name
            if candidate.suffix.lower() in extensions and candidate.is_file():
                found = True
                yield candidate
    if not found:
        raise FileNotFoundError(f'No {", ".join(sorted(extensions))} files found in source directory: {path}')


def _raise_walk_error(error: OSError) -> None:
    raise error


def _encoding_option(source: Mapping[str, Any]) -> str:
    encoding = source.get('encoding', 'utf-8')
    if not isinstance(encoding, str) or not encoding:
        raise ValueError('encoding must be a codec name or auto')
    if encoding.lower() == 'auto':
        return 'auto'
    try:
        # TextIOWrapper also rejects byte-to-byte transforms such as base64_codec.
        with io.TextIOWrapper(io.BytesIO(), encoding=encoding) as stream:
            return codecs.lookup(stream.encoding).name
    except LookupError:
        raise ValueError('encoding must be a supported text codec or auto') from None


def _encoding_metadata(binary: io.BufferedReader, encoding: str, source_format: str) -> dict[str, Any]:
    if encoding != 'auto':
        # Decode partial UTF-8 signatures as bad bytes, not an empty file.
        if encoding == 'utf-8-sig' and not binary.peek(3).startswith(codecs.BOM_UTF8):
            encoding = 'utf-8'
        if (encoding == 'utf-8' and source_format not in ('txt', 'code')
                and binary.peek(3).startswith(codecs.BOM_UTF8)):
            return {'encoding': 'utf-8-sig', 'encoding_confidence': 1.0,
                    'encoding_detection': 'configured', 'encoding_bom': 'utf-8'}
        return {'encoding': encoding, 'encoding_confidence': 1.0, 'encoding_detection': 'configured'}

    probe = binary.peek(4096)[:4096]
    for marker, structured_codec, text_codec in _BYTE_ORDER_MARKS:
        if probe.startswith(marker):
            return {
                'encoding': text_codec if source_format in ('txt', 'code') else structured_codec,
                'encoding_confidence': 1.0,
                'encoding_detection': 'bom',
                'encoding_bom': text_codec,
            }

    metadata: dict[str, Any] = {'encoding': 'utf-8', 'encoding_bom': None}
    try:
        codecs.getincrementaldecoder('utf-8')().decode(probe, final=False)
    except UnicodeDecodeError:
        metadata.update(
            encoding_confidence=0.0,
            encoding_detection='inconclusive',
            encoding_detection_error='Input has no recognized BOM and is not UTF-8-compatible',
        )
    else:
        metadata.update(
            encoding_confidence=0.5 if probe.isascii() or not probe else 0.9,
            encoding_detection='utf8_compatible',
        )
    return metadata
