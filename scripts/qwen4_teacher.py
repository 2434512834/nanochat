"""Produce verified text targets from a loopback-only Qwen4-35B-A3B server."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from nanochat.training_routes.admission import parse_training_row, prompt_key, required_text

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
    expected = required_text(row.get("answer"), "answer").strip()
    method = row.get("match", "exact")
    if method not in ("exact", "last_line"):
        raise ValueError("Unknown teacher verifier")
    if not text or "\ufffd" in text or "<|" in text or "<think>" in text or "</think>" in text:
        return False
    result = text if method == "exact" else text.splitlines()[-1]
    return result.strip() == expected


def teacher_name(server_id):
    if server_id not in (COMPACT, MODEL, "Qwen4-35B-A3B"):
        raise ValueError(f"Unexpected Qwen4 teacher: {server_id!r}")
    return f"{MODEL} ({server_id})"


def read_manifest(root):
    meta = parse_training_row((root / "manifest.json").read_text(encoding="utf-8"))
    teacher_name(meta.get("server_id"))
    if meta.get("version") != 1 or meta.get("model") != MODEL:
        raise ValueError("Expected a Qwen4-35B-A3B teacher manifest v1")
    for split in SPLITS:
        info = meta.get(split)
        if (not isinstance(info, dict) or type(info.get("count")) is not int or info["count"] < 1
                or not isinstance(info.get("sha256"), str) or len(info["sha256"]) != 64):
            raise ValueError(f"Invalid teacher manifest: {split}")
    return meta


def check_pack(root):
    meta = read_manifest(root)
    identity = teacher_name(meta["server_id"])
    rows = []
    for split in SPLITS:
        path = root / f"{split}.jsonl"
        if sha256(path.read_bytes()).hexdigest() != meta[split]["sha256"]:
            raise ValueError(f"Teacher data changed: {path}")
        samples = list(records(path))
        if not samples or len(samples) != meta[split]["count"]:
            raise ValueError(f"Missing teacher samples: {path}")
        for row in samples:
            if (row.get("teacher") != identity or row.get("split") != split or "messages" in row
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
        originals = [parse_training_row(line) for line in raw.decode("utf-8").splitlines()]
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
                next(encode_row(row, "distill", tokenizer, args.max_seq_len))
            except ValueError as exc:
                raise ValueError(f"Qwen4 {split} sample {row['sample_id']}: {exc}") from exc


def produce(prompts, output, *, port=18089, windows=False, server_id=COMPACT, max_tokens=192):
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    if not 1 <= port <= 65535 or not 1 <= max_tokens <= 8192:
        raise ValueError("Invalid port or generation limit")
    identity = teacher_name(server_id)
    raw = prompts.read_bytes()
    rows = [parse_training_row(line) for line in raw.decode("utf-8").splitlines()]
    validate(rows)
    for row in rows:
        if set(row) - {"split", "sample_id", "group_id", "parent_id", "prompt", "answer", "match"}:
            raise ValueError("Unknown teacher prompt field")
        accepted(row, "")
    if {row["split"] for row in rows} != set(SPLITS):
        raise ValueError("Need both training and validation prompts")
    if server_id not in {item["id"] for item in api(port, windows)["data"]}:
        raise ValueError(f"Teacher service does not list {server_id}")
    outputs = {split: [] for split in SPLITS}
    rejected = []
    for row in rows:
        result = api(port, windows, dict(model=server_id, stream=False, temperature=0,
                     max_tokens=max_tokens, messages=[dict(role="user", content=row["prompt"])]))
        if result.get("model") != server_id or len(result.get("choices", [])) != 1:
            raise ValueError("Unexpected teacher identity or choice count")
        choice = result["choices"][0]
        message = choice["message"]
        text = message.get("content")
        if (choice.get("finish_reason") != "stop" or message.get("role") != "assistant"
                or not isinstance(text, str) or not accepted(row, text.strip())):
            rejected.append(row["sample_id"])
            continue
        outputs[row["split"]].append(dict(row, teacher=identity, response=text.strip()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        meta = dict(version=1, model=MODEL, server_id=server_id, prompt_sha256=sha256(raw).hexdigest(),
                    max_tokens=max_tokens, temperature=0, rejected=rejected, includes_prompts=True)
        (stage / "prompts.jsonl").write_bytes(raw)
        for split, generated in outputs.items():
            content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in generated).encode()
            (stage / f"{split}.jsonl").write_bytes(content)
            meta[split] = dict(count=len(generated), sha256=sha256(content).hexdigest())
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        check_pack(stage)
        stage.rename(output)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--prompts", type=Path, default=Path("data/teachers/qwen4_prompts.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--server-id", default=COMPACT)
    parser.add_argument("--windows", action="store_true", help="Use the Windows loopback from WSL")
    parser.add_argument("--max-tokens", type=int, default=192)
    print(json.dumps(produce(**vars(parser.parse_args())), indent=2))
