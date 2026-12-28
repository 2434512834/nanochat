"""Local teacher or student rejection sampling, with the same interactive verifier as RLVR."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from data.zh_skills.publish import encode
from nanochat.agent.inference import GenerationLimit
from nanochat.agent.trajectories import verified_episode
from nanochat.training_routes.admission import parse_training_row
from .generation import digest
from .publish import FORMAT, output_folder
from .views import demonstration


def _source(root, manifest, split):
    name = f"agent/{split}.jsonl"
    path = root / name
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Unexpected KD source link")
    checksum = sha256()
    rows = 0
    with path.open("rb") as stream:
        for raw in stream:
            checksum.update(raw)
            row = parse_training_row(raw)
            meta = row["agent_metadata"]
            if (row["split"] != split or meta["split"] != split or row["verifier"] != "agent"
                    or row["environment"].get("protocol_version") != 2
                    or not row["environment"].get("interactive")
                    or digest(row["environment"]) != meta["environment_sha256"]):
                raise ValueError("Invalid local KD source")
            rows += 1
            yield row
    if not rows or checksum.hexdigest() != manifest["files"][name] or rows != manifest["counts"][name]:
        raise ValueError(f"Changed KD input: {name}")


def distill(root, output, responder, *, role, attempts=1, seed=42):
    if role not in ("student", "teacher") or type(attempts) is not int or attempts < 1:
        raise ValueError("Expected teacher/student and positive attempts")
    root = Path(root)
    manifest_file = root / "manifest.json"
    if root.is_symlink() or manifest_file.is_symlink():
        raise ValueError("Unexpected Agent dataset link")
    raw_manifest = manifest_file.read_bytes()
    manifest = parse_training_row(raw_manifest)
    if manifest["format"] != FORMAT:
        raise ValueError("Expected an agent-zh-v2 dataset")
    counts, files = Counter(), {}
    model_id = responder.checkpoint_id
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("Missing model checkpoint ID")
    # Reconstruct the source isolation index before any model call. Sealed test
    # files are never opened or sampled by this route.
    from .publish import SplitAudit
    audit = SplitAudit()
    for split in ("train", "dev"):
        for row in _source(root, manifest, split):
            audit.add(row)
    with output_folder(output) as stage:
        (stage / "kd").mkdir()
        failure_hash = sha256()
        with (stage / "failures.jsonl").open("xb") as failures:
            for split in ("train", "dev"):
                name = f"kd/{split}.jsonl"
                checksum = sha256()
                counts[name] = 0
                with (stage / name).open("xb") as target:
                    for row in _source(root, manifest, split):
                        for attempt in range(attempts):
                            responder.seed = int(digest([seed, row["sample_id"], attempt])[:8], 16) % 2**31
                            trace = []

                            def respond(messages, turn):
                                action = responder(messages, turn)
                                trace.append({"action": action, "prior_observation": (
                                    messages[-1]["content"] if turn else None)})
                                return action

                            try:
                                messages = verified_episode(
                                    row["prompt"], [], respond, "agent", "", row["environment"])
                                failure = "REJECTED_EPISODE"
                            except GenerationLimit as exc:
                                messages, failure = None, str(exc)
                            if messages is not None:
                                raw = encode(demonstration(
                                    row, messages, role, model_id, seed=responder.seed, attempt=attempt))
                                checksum.update(raw)
                                target.write(raw)
                                counts[name] += 1
                                break
                            raw = encode(dict(split=split, sample_id=row["sample_id"], seed=responder.seed,
                                              attempt=attempt, reason=failure, trace=trace,
                                              final_generation=responder.last))
                            failure_hash.update(raw)
                            failures.write(raw)
                            counts["failures.jsonl"] += 1
                files[name] = checksum.hexdigest()
        if manifest_file.read_bytes() != raw_manifest:
            raise ValueError("Source manifest changed during local KD")
        files["failures.jsonl"] = failure_hash.hexdigest()
        ready = all(counts[f"kd/{s}.jsonl"] for s in ("train", "dev"))
        report = dict(format="agent-local-kd-v2", ready=ready, source_sha256=sha256(raw_manifest).hexdigest(),
                      role=role, checkpoint_id=model_id, seed=seed, attempts=attempts, counts=counts, files=files,
                      temperature=responder.temperature, episode_budget=responder.episode_budget,
                      reply_budget=responder.reply_budget)
        (stage / "manifest.json").write_bytes(encode(report))
    return report
