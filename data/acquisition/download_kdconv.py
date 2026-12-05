#!/usr/bin/env python3
"""Download the official KdConv dialogue splits and knowledge bases."""

import argparse
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

REVISION = "653db76432de09a004ba708a68f8bbd5500e6bec"
ARCHIVE_URL = f"https://codeload.github.com/thu-coai/KdConv/zip/{REVISION}"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "raw" / "kdconv"
DOMAINS = ("film", "music", "travel")
SPLITS = ("train.json", "dev.json", "test.json")


def write_dataset_file(content: bytes, destination: Path, expected_type: type) -> None:
    data = json.loads(content)
    if not isinstance(data, expected_type) or not data:
        raise ValueError(f"Unexpected KdConv data for {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=destination.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with TemporaryFile() as archive_file:
        with urlopen(ARCHIVE_URL, timeout=60) as response:
            copyfileobj(response, archive_file)
        with ZipFile(archive_file) as archive:
            for domain in DOMAINS:
                knowledge_base = f"kb_{domain}.json"
                for filename in (*SPLITS, knowledge_base):
                    source = f"KdConv-{REVISION}/data/{domain}/{filename}"
                    destination = args.output_dir / domain / filename
                    expected_type = dict if filename == knowledge_base else list
                    write_dataset_file(archive.read(source), destination, expected_type)
                    print(f"Downloaded {destination}", flush=True)


if __name__ == "__main__":
    main()
