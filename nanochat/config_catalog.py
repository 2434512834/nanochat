"""Read a configuration file or a named profile from a shared YAML catalog."""

from pathlib import Path

import yaml


DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "configs" / "experiments" / "catalog.yaml"


def read_yaml_profile(reference, section, *, loader=yaml.SafeLoader):
    path, separator, name = str(reference).partition("#")
    document = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=loader)
    if not separator:
        return document
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError(f"Expected version 1 catalog: {path}")
    profiles = document.get(section)
    value = profiles.get(name) if isinstance(profiles, dict) else None
    if not name or not isinstance(value, dict):
        raise ValueError(f"Unknown {section} profile {name!r} in {path}")
    return value
