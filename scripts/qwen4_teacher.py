"""Verify text targets from offline Qwen4-35B-A3B responses or a loopback server."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from data.session_identity import compact_hash
from nanochat.reasoning.verifier import VERIFIER_VERSION
from nanochat.training_routes.admission import parse_training_row, prompt_key, read_jsonl_snapshot, required_text
from nanochat.training_routes.teacher_targets import grade, select_targets, validate_prompt

MODEL = "Qwen/Qwen4-35B-A3B"
COMPACT = "qwen4-35b-a3b-compact"
PACK = Path("data/teachers/qwen4_35b_a3b")
SPLITS = ("train", "validation")


def api(port, windows, body=None):
    # WSL can use the Windows loopback without exposing the teacher on the LAN.
    endpoint = "models" if body is None else "chat/completions"
    command = ["curl.exe" if windows else "curl", "--disable", "--noproxy", "*",
               "--fail", "--silent", "--show-error", "--max-time", "300", "--max-filesize", "2097152"]
    if body is not None:
        command.extend(["-H", "Content-Type: application/json", "--data-binary", "@-"])
    command.append(f"http://127.0.0.1:{port}/v1/{endpoint}")
    reply = subprocess.run(command, input=None if body is None else json.dumps(body, ensure_ascii=False).encode(),
                           stdout=subprocess.PIPE, check=True, timeout=310)
    return parse_training_row(reply.stdout.decode("utf-8"))


def records(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield parse_training_row(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number} {exc}") from exc


def validate(rows):
    ids, prompts, groups = set(), set(), {}
    for row in rows:
        split = row.get("split")
        if split not in SPLITS:
            raise ValueError("Expected train or validation split")
        name = required_text(row.get("sample_id"), "sample_id")
        key = prompt_key(row.get("prompt"))
        if name in ids or key in prompts:
            raise ValueError(f"Duplicate sample or prompt at {name}")
        ids.add(name)
        prompts.add(key)
        for field in ("sample_id", "parent_id", "group_id"):
            if field in row:
                value = required_text(row[field], field)
                group = ("group" if field == "group_id" else "sample", value.strip())
                if groups.setdefault(group, split) != split:
                    raise ValueError(f"Cross-split family at {name}")


def accepted(row, text):
    return grade(row, text)["reason_code"] == "ok"


def teacher_name(server_id):
    if server_id not in (COMPACT, MODEL, "Qwen4-35B-A3B"):
        raise ValueError(f"Unexpected Qwen4 teacher: {server_id!r}")
    return f"{MODEL} ({server_id})"


def read_manifest(root):
    meta = parse_training_row((root / "manifest.json").read_text(encoding="utf-8"))
    teacher_name(meta.get("server_id"))
    if type(meta.get("version")) is not int or meta["version"] not in (1, 2) or meta.get("model") != MODEL:
        raise ValueError("Expected a Qwen4-35B-A3B teacher manifest v1 or v2")
    for split in SPLITS:
        info = meta.get(split)
        if (not isinstance(info, dict) or type(info.get("count")) is not int or info["count"] < 1
                or not isinstance(info.get("sha256"), str) or len(info["sha256"]) != 64):
            raise ValueError(f"Invalid teacher manifest: {split}")
    return meta


def check_pack(root):
    meta = read_manifest(root)
    if meta["version"] == 2:
        return _check_export(root, meta)
    identity = teacher_name(meta["server_id"])
    rows = []
    for split in SPLITS:
        path = root / f"{split}.jsonl"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != meta[split]["sha256"]:
            raise ValueError(f"Teacher data changed: {path}")
        samples = list(read_jsonl_snapshot(raw, path))
        if not samples or len(samples) != meta[split]["count"]:
            raise ValueError(f"Missing teacher samples: {path}")
        for row in samples:
            if (row.get("teacher") != identity or row.get("split") != split or "messages" in row
                    or row.get("match") == "steps"
                    or not accepted(row, required_text(row.get("response"), "response"))):
                raise ValueError(f"Unverified teacher row in {path}")
        rows.extend(samples)
    validate(rows)
    # Older external packs can be self-contained targets without their input file.
    # The bundled pack and new exports must also agree with the original questions.
    bundled = root.resolve() == PACK.resolve()
    source = PACK.parent / "qwen4_prompts.jsonl" if bundled else root / "prompts.jsonl"
    if bundled or meta.get("includes_prompts") or source.exists():
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != meta["prompt_sha256"]:
            raise ValueError("Teacher prompt source changed")
        originals = list(read_jsonl_snapshot(raw, source))
        validate(originals)
        pending = {row["sample_id"]: row for row in originals}
        for row in rows:
            if pending.pop(row["sample_id"], None) != {
                    k: v for k, v in row.items() if k not in ("teacher", "response")}:
                raise ValueError("Teacher row differs from its source prompt")
        if sorted(pending) != sorted(meta["rejected"]):
            raise ValueError("Teacher rejection list differs from its source prompts")
    return meta


def check_student_inputs(stage, tokenizer):
    """Reject overlong targets with the actual student tokenizer before BASE."""
    from nanochat.training_routes.encoding import encode_row
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--max-seq-len", type=int, required=True)
    args, _ = parser.parse_known_args(stage["args"])
    root = Path(stage["qwen4_teacher"]["directory"])
    for split in SPLITS:
        for row in records(root / f"{split}.jsonl"):
            try:
                next(encode_row(row, "distill", tokenizer, args.max_seq_len,
                                validation=split == "validation"))
            except ValueError as exc:
                raise ValueError(f"Qwen4 {split} sample {row['sample_id']}: {exc}") from exc


def _questions(raw, offline):
    rows = list(read_jsonl_snapshot(raw, "prompts.jsonl"))
    validate(rows)
    compact, problems = {}, {}
    for row in rows:
        # Strict UTF-8 encoding also rejects escaped lone surrogates in JSON strings.
        json.dumps(row, ensure_ascii=False).encode()
        validate_prompt(row, offline=offline)
        if compact.setdefault(compact_hash(row["prompt"]), row["split"]) != row["split"]:
            raise ValueError("Cross-split teacher prompt")
        if row.get("match") == "steps":
            goal = row["goal"]
            problem = (goal["kind"], goal.get("operation"), tuple(sorted(row["facts"].items())))
            if problems.setdefault(problem, row["split"]) != row["split"]:
                raise ValueError("Cross-split teacher problem")
    if {row["split"] for row in rows} != set(SPLITS):
        raise ValueError("Need both training and validation prompts")
    return rows


def _generate(rows, port, windows, server_id, max_tokens):
    if server_id not in {item["id"] for item in api(port, windows)["data"]}:
        raise ValueError(f"Teacher service does not list {server_id}")
    for row in rows:
        result = api(port, windows, dict(model=server_id, stream=False, temperature=0,
                     max_tokens=max_tokens, messages=[dict(role="user", content=row["prompt"])]))
        if result.get("model") != server_id or len(result.get("choices", [])) != 1:
            raise ValueError("Unexpected teacher identity or choice count")
        choice = result["choices"][0]
        message = choice["message"]
        text = message.get("content")
        reason = choice.get("finish_reason") if message.get("role") == "assistant" else "wrong_role"
        yield dict(sample_id=row["sample_id"], prompt=row["prompt"], model=server_id,
                   finish_reason=reason or "unknown", response=text if isinstance(text, str) else "")


def _jsonl(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode() for row in rows)


def _export(rows, responses, server_id):
    attempts = read_jsonl_snapshot(responses, "responses.jsonl")
    files, rejected = select_targets(rows, attempts, server_id, teacher_name(server_id))
    stats, contents = {}, {}
    for name, samples in files.items():
        raw = contents[name] = _jsonl(samples)
        stats[name] = dict(count=len(samples), sha256=sha256(raw).hexdigest())
    return contents, dict(rejected=rejected, train=stats.pop("train"), validation=stats.pop("validation"),
                          views=stats, verifier=VERIFIER_VERSION)


def _check_export(root, meta):
    """Replay selection and derivation from the two exact input snapshots."""
    if meta.get("source") not in ("offline", "loopback"):
        raise ValueError("Invalid teacher source")
    raw = (root / "prompts.jsonl").read_bytes()
    responses = (root / "responses.jsonl").read_bytes()
    if sha256(raw).hexdigest() != meta.get("prompt_sha256"):
        raise ValueError("Teacher prompt source changed")
    if sha256(responses).hexdigest() != meta.get("response_sha256"):
        raise ValueError("Teacher response source changed")
    rows = _questions(raw, meta["source"] == "offline")
    files, expected = _export(rows, responses, meta["server_id"])
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Teacher verification manifest changed")
    for name, content in files.items():
        path = root / f"{name}.jsonl"
        if path.read_bytes() != content:
            raise ValueError(f"Teacher data changed: {path}")
    return meta


def produce(prompts, output, *, port=18089, windows=False, server_id=COMPACT, max_tokens=192, responses=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new output directory: {output}")
    if not 1 <= port <= 65535 or not 1 <= max_tokens <= 8192:
        raise ValueError("Invalid port or generation limit")
    teacher_name(server_id)
    raw = prompts.read_bytes()
    offline = responses is not None
    rows = _questions(raw, offline)
    candidates = responses.read_bytes() if offline else _jsonl(_generate(rows, port, windows, server_id, max_tokens))
    files, stats = _export(rows, candidates, server_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        meta = dict(version=2, model=MODEL, server_id=server_id, prompt_sha256=sha256(raw).hexdigest(),
                    response_sha256=sha256(candidates).hexdigest(), source="offline" if offline else "loopback",
                    includes_prompts=True, **stats)
        if not offline:
            meta.update(max_tokens=max_tokens, temperature=0)
        (stage / "prompts.jsonl").write_bytes(raw)
        (stage / "responses.jsonl").write_bytes(candidates)
        for name, content in files.items():
            path = stage / f"{name}.jsonl"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        check_pack(stage)
        if prompts.read_bytes() != raw or (offline and responses.read_bytes() != candidates):
            raise ValueError("Teacher source changed during generation")
        stage.rename(output)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--prompts", type=Path, default=Path("data/teachers/qwen4_prompts.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--responses", type=Path, help="Offline candidate JSONL. Never contact a teacher service.")
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--server-id", default=COMPACT)
    parser.add_argument("--windows", action="store_true", help="Use the Windows loopback from WSL")
    parser.add_argument("--max-tokens", type=int, default=192)
    print(json.dumps(produce(**vars(parser.parse_args())), indent=2))
