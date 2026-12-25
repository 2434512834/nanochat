"""Explicit corpus/Agent adapters for finite local recipes. No tools or model calls at import."""
from pathlib import Path

from nanochat.training_routes.admission import parse_training_row


def source_paths(source):
    root = Path(source["path"]).resolve(strict=True)
    if source["kind"] == "agent":
        view = source.get("view", "sft")
        if view not in {"sft", "kd"}:
            raise ValueError("Only positive Agent demonstrations belong in local SFT")
        return [root / name / (split + ".jsonl")
                for split in ("train", "dev") for name in (view, "agent")]
    return [root / (split + ".jsonl") for split in ("train", "dev")]


def review_paths(source):
    root = Path(source["review"]).resolve(strict=True)
    return root / "manifest.json", root / "decisions.jsonl"


def _reviewed(source, path, rows):
    """Join an immutable, explicitly pinned review by file bytes and physical record number."""
    from eval.fixed_scoring import sha256_file

    manifest, decisions = review_paths(source)
    if (manifest.is_symlink() or decisions.is_symlink()
            or sha256_file(manifest) != source["review_sha256"]
            or sha256_file(decisions) != parse_training_row(manifest.read_bytes())["artifacts"][decisions.name]):
        raise ValueError("Corpus review identity mismatch")
    expected = sha256_file(path)
    labels = {}
    with decisions.open("rb") as stream:
        for line in stream:
            item = parse_training_row(line)
            if item["file"] != path.as_posix() or item["dataset_id"] != source["dataset_id"]:
                continue
            position = item["position"]
            if (item["split"] != "train" or item["file_sha256"] != expected
                    or type(position) is not int or not 1 <= position <= len(rows) or position in labels):
                raise ValueError("Stale or ambiguous corpus decision")
            labels[position] = item
    if len(labels) != len(rows):
        raise ValueError("Incomplete corpus review")
    return [dict(row, quality_bucket=labels[i]["quality_bucket"], quality_score=labels[i]["quality_score"])
            for i, row in enumerate(rows, 1) if labels[i]["decision"] == "keep"
            and labels[i]["quality_bucket"] in {"A", "B", "C"}]


def _agent(row, scene, split, view):
    from data.agent_zh.generation import FIELDS, digest
    from nanochat.agent.session import validate_interactive
    from nanochat.agent.trajectories import verified_episode
    from nanochat.training_routes.agent_examples import clean_messages

    m = row["agent_metadata"]
    original = scene["agent_metadata"]
    env = scene["environment"]
    messages = row["messages"]
    if (scene["split"] != split or row["split"] != split or m["split"] != split
            or any(row[k] != scene[k] or m[k] != row[k] for k in FIELDS)
            or any(m[k] != value for k, value in original.items())
            or scene["verifier"] != "agent" or env.get("interactive") is not True
            or digest(env) != m["environment_sha256"] or digest(messages) != m["trajectory_sha256"]
            or m.get("verified") is not True or m["view"] != view):
        raise ValueError("Agent scenario, trajectory or split identity changed")
    # Replay only the existing simulator. The menu comes exclusively from the bound scene.
    if env.get("protocol_version") != 2:
        raise ValueError("Local Agent mixtures require native v2 scenes")
    validate_interactive("agent", [], env)
    actions = messages[1::2]
    replay = verified_episode(scene["prompt"], [],
                              lambda _, n: actions[n]["content"] if n < len(actions) else None,
                              "agent", scene["answer"], env)
    if replay != messages:
        raise ValueError("Agent replay differs from demonstration")
    clean, skip = clean_messages(messages, "distill")
    return dict(row, messages=clean, agent_skip=sorted(skip), task=m["task_family"],
                difficulty=m["difficulty"], environment_id=m["environment_sha256"],
                trajectory_id=m["trajectory_sha256"])


def load_rows(source, split):
    if split not in ("train", "dev"):
        raise ValueError("Local SFT may only consume train/dev")
    root = Path(source["path"]).resolve(strict=True)
    view = source.get("view", "sft") if source["kind"] == "agent" else ""
    path = root / view / (split + ".jsonl")
    if path.resolve(strict=True) != path or not path.is_relative_to(root):
        raise ValueError("Unexpected recipe input link")
    with path.open("rb") as stream:
        rows = [parse_training_row(line) for line in stream]
    if any(r.get("split", split) != split for r in rows):
        raise ValueError("Wrong data split")
    if "review" in source and split == "train":
        rows = _reviewed(source, path, rows)
    if view:
        scenes = {}
        with (root / "agent" / path.name).open("rb") as stream:
            for line in stream:
                scene = parse_training_row(line)
                if scene["sample_id"] in scenes:
                    raise ValueError("Duplicate Agent scene")
                scenes[scene["sample_id"]] = scene
        return [_agent(row, scenes[row["sample_id"]], split, view) for row in rows]
    return rows


def render_agent(tokenizer, row):
    from nanochat.chat_protocol import render_supervised_conversation
    from nanochat.supervised_loss import REGION_IDS
    from nanochat.training_routes.agent_examples import agent_mask

    ids, mask, regions = render_supervised_conversation(tokenizer, row)
    assistant_tokens = sum(mask)
    stats = agent_mask(tokenizer, row["messages"], ids, mask, set(row["agent_skip"]), "distill")
    stats["assistant_tokens"] = assistant_tokens
    regions = [region if keep else REGION_IDS["ignore"] for region, keep in zip(regions, mask, strict=True)]
    if sum(mask) != stats["action_tokens"] + stats["answer_tokens"]:
        raise ValueError("Unexpected Agent supervision outside action and finish turns")
    return ids, mask, regions, stats


def split_guard(train, dev):
    """Group related views without merging different environments sharing a public question."""
    def keys(rows):
        for row in rows:
            for field in ("parent_id", "group_id", "semantic_cluster", "environment_id", "trajectory_id",
                          "document_id"):
                if row.get(field) is not None:
                    yield field, str(row[field])
            meta = row.get("agent_metadata", {})
            if meta:
                yield "question", meta["question_sha256"]
                for key in meta.get("source_document", []):
                    yield "source_document", key
    if set(keys(dev)).intersection(keys(train)):
        raise ValueError("Derived sample, document or Agent scenario crosses train/dev")
