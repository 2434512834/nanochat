"""Convert local math rollout/curriculum JSONL into SFT and RLVR records.

Default outputs live under D:/data/chat, matching the project data convention.
The input reader is intentionally flexible because historical math rollouts in
this workspace used a few compatible field names.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
import time
import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path

from nanochat.runtime.paths import default_base_dir
from nanochat.report_artifacts import ensure_distinct_paths, validate_output_target
from tasks.verifiers import extract_math_answer

DATA_ROOT = Path(default_base_dir())
DEFAULT_INPUT = (
    DATA_ROOT
    / "nanochat_math_20260718"
    / "math_rollout_curriculum_v1_expanded_s20260723"
    / "train.jsonl"
)
DEFAULT_SFT_OUTPUT = DATA_ROOT / "reasoning" / "zh_math_code.train.jsonl"
DEFAULT_RL_OUTPUT = DATA_ROOT / "reasoning" / "zh_math_code.multidomain.train.jsonl"
DEFAULT_LIMIT = 200_000


def _as_text(value):
    return "" if value is None else str(value).strip()


def _pick(row: Mapping[str, object], *keys):
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def normalize_math_row(row: Mapping[str, object], index: int, *, source_name: str) -> dict:
    if not isinstance(row, Mapping):
        raise ValueError(f"{source_name}:{index + 1}: row must be an object")
    messages = row.get("messages")
    prompt = ""
    completion = ""
    if isinstance(messages, list):
        # Select the last complete user/assistant exchange.  Combining the
        # first user turn with the last assistant turn creates a fabricated
        # training pair for multi-turn conversations.
        assistant_index = None
        for message_index in range(len(messages) - 1, -1, -1):
            message = messages[message_index]
            if (
                isinstance(message, Mapping)
                and message.get("role") == "assistant"
                and _as_text(message.get("content"))
            ):
                assistant_index = message_index
                completion = _as_text(message.get("content"))
                break
        if assistant_index is not None:
            for message_index in range(assistant_index - 1, -1, -1):
                message = messages[message_index]
                if (
                    isinstance(message, Mapping)
                    and message.get("role") == "user"
                    and _as_text(message.get("content"))
                ):
                    prompt = _as_text(message.get("content"))
                    break
    prompt = prompt or _pick(row, "prompt", "question", "problem", "instruction", "input")
    completion = completion or _pick(
        row, "completion", "answer", "solution", "response", "output", "target"
    )
    expected = _pick(
        row, "expected", "expected_answer", "final_answer", "canonical_answer", "label"
    )
    if not expected:
        expected = extract_math_answer(completion)
    if not prompt or not completion or not expected:
        raise ValueError(f"{source_name}:{index + 1}: cannot infer prompt/completion/expected")
    record_id = _pick(row, "id", "uid") or f"{Path(source_name).stem}-{index:08d}"
    return {
        "id": record_id,
        "prompt": prompt,
        "completion": completion,
        "expected": expected,
        "metadata": {
            "source": source_name,
            "source_index": index,
            **dict(row.get("metadata", {}) if isinstance(row.get("metadata"), Mapping) else {}),
        },
    }


def sft_record(normalized: Mapping[str, object]) -> dict:
    return {
        "messages": [
            {"role": "user", "content": normalized["prompt"]},
            {"role": "assistant", "content": normalized["completion"]},
        ],
        "sft_options": {
            "source": "math_curriculum",
            "truncation": "error",
        },
        "metadata": {
            "id": normalized["id"],
            "expected_answer": normalized["expected"],
            **dict(normalized.get("metadata", {})),
        },
    }


def multidomain_record(normalized: Mapping[str, object]) -> dict:
    return {
        "id": normalized["id"],
        "domain": "math",
        "prompt": normalized["prompt"],
        "system": "",
        "target": normalized["completion"],
        "verifier": {
            "type": "math_answer",
            "expected": normalized["expected"],
            "tolerance": 1e-9,
        },
        "process_checks": [],
        "metadata": {
            "curriculum": "zh_math_code",
            **dict(normalized.get("metadata", {})),
        },
    }


def _temporary_output(path: Path) -> tuple[int, Path]:
    fd, name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    return fd, Path(name)


def _unique_backup(path: Path) -> Path:
    for counter in range(1000):
        candidate = path.with_name(
            f".{path.name}.backup.{os.getpid()}.{time.time_ns()}.{counter}"
        )
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise RuntimeError(f"could not allocate backup path for {path}")


def _same_regular_file(path: Path, identity: tuple[int, int]) -> bool:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino) == identity


def _publish_output_pair(pairs, *, overwrite: bool) -> None:
    if not overwrite:
        published = []
        try:
            for temporary, target in pairs:
                identity = temporary.stat().st_dev, temporary.stat().st_ino
                os.link(temporary, target)
                published.append((target, identity))
        except BaseException:
            for target, identity in reversed(published):
                if _same_regular_file(target, identity):
                    target.unlink()
            raise
        return

    backups = {}
    published = []
    try:
        for _, target in pairs:
            validate_output_target(target, overwrite=True)
            if target.exists():
                backup = _unique_backup(target)
                target.replace(backup)
                backups[target] = backup
        for temporary, target in pairs:
            stat_result = temporary.stat()
            identity = stat_result.st_dev, stat_result.st_ino
            os.replace(temporary, target)
            published.append((target, identity))
    except BaseException as publish_error:
        rollback_errors = []
        for target, identity in reversed(published):
            try:
                if _same_regular_file(target, identity):
                    target.unlink()
            except OSError as exc:
                rollback_errors.append(exc)
        for target, backup in reversed(tuple(backups.items())):
            try:
                if target.exists() or target.is_symlink():
                    raise RuntimeError(f"cannot restore {target}; publish target is occupied")
                backup.replace(target)
            except BaseException as exc:
                rollback_errors.append(exc)
        if rollback_errors:
            preserved = ", ".join(str(path) for path in backups.values() if path.exists())
            raise RuntimeError(
                "output publish failed and rollback was incomplete; "
                f"preserved backups: {preserved or 'none'}"
            ) from publish_error
        raise
    for backup in backups.values():
        try:
            backup.unlink()
        except OSError as exc:
            warnings.warn(
                f"outputs were published but backup cleanup failed for {backup}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


def convert(
    input_path: Path,
    sft_output: Path,
    rl_output: Path,
    *,
    limit: int,
    overwrite: bool = False,
) -> dict:
    if limit < 1:
        raise ValueError("limit must be positive")
    ensure_distinct_paths(
        {
            "input": input_path,
            "SFT output": sft_output,
            "RL output": rl_output,
        }
    )
    validate_output_target(sft_output, overwrite=overwrite)
    validate_output_target(rl_output, overwrite=overwrite)
    sft_output.parent.mkdir(parents=True, exist_ok=True)
    rl_output.parent.mkdir(parents=True, exist_ok=True)
    sft_fd, sft_temporary = _temporary_output(sft_output)
    try:
        rl_fd, rl_temporary = _temporary_output(rl_output)
    except BaseException:
        os.close(sft_fd)
        sft_temporary.unlink(missing_ok=True)
        raise
    rows = 0
    try:
        with ExitStack() as stack:
            sft = stack.enter_context(os.fdopen(sft_fd, "w", encoding="utf-8"))
            sft_fd = -1
            rl = stack.enter_context(os.fdopen(rl_fd, "w", encoding="utf-8"))
            rl_fd = -1
            source = stack.enter_context(input_path.open(encoding="utf-8"))
            for index, line in enumerate(source):
                if rows >= limit:
                    break
                if not line.strip():
                    continue
                normalized = normalize_math_row(
                    json.loads(line), index, source_name=str(input_path)
                )
                sft.write(
                    json.dumps(sft_record(normalized), ensure_ascii=False, sort_keys=True) + "\n"
                )
                rl.write(
                    json.dumps(multidomain_record(normalized), ensure_ascii=False, sort_keys=True)
                    + "\n"
                )
                rows += 1
            sft.flush()
            os.fsync(sft.fileno())
            rl.flush()
            os.fsync(rl.fileno())
        if rows == 0:
            raise ValueError(f"no rows converted from {input_path}")
        _publish_output_pair(
            ((sft_temporary, sft_output), (rl_temporary, rl_output)),
            overwrite=overwrite,
        )
    finally:
        if sft_fd >= 0:
            os.close(sft_fd)
        if rl_fd >= 0:
            os.close(rl_fd)
        sft_temporary.unlink(missing_ok=True)
        rl_temporary.unlink(missing_ok=True)
    return {
        "input": str(input_path),
        "sft_output": str(sft_output),
        "rl_output": str(rl_output),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--sft-output", type=Path, default=DEFAULT_SFT_OUTPUT)
    parser.add_argument("--rl-output", type=Path, default=DEFAULT_RL_OUTPUT)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = convert(
        args.input,
        args.sft_output,
        args.rl_output,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
