"""Publish grouped Chinese tasks and segregated views for the native trainers."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from nanochat.training_routes.admission import parse_training_row, prompt_key, required_text, reward_question_key
from .curriculum import GENERALIZATION_REVISIONS, GENERATOR_REVISIONS, SPLITS, TASKS, VERSION, generate_group

FORMAT = "zh-grouped-jsonl-v1"


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf8")


def generate(config):
    """Reject collisions as whole groups. Reproducible regardless of Python hash seed."""
    if "tracks" in config:
        from .tracks import generate as track_groups
        yield from track_groups(config)
        return
    if "specialist_course" in config:
        from .specialists.course import generate as specialist_groups
        yield from specialist_groups(config)
        return
    if set(config) - {"seed", "groups", "tasks", "generator"}:
        raise ValueError("Unknown dataset option")
    groups, seed = config["groups"], config["seed"]
    tasks = config.get("tasks", list(TASKS))
    if (type(seed) is not int or not isinstance(tasks, list) or not tasks
            or len(set(tasks)) != len(tasks) or set(tasks) - set(TASKS)
            or set(groups) != set(SPLITS)
            or any(type(n) is not int or n < 1 for n in groups.values())):
        raise ValueError("Expected an integer seed, distinct tasks and positive counts in all four splits")
    options = config.get("generator", {})
    if not isinstance(options, dict) or set(options) - {
            "min_length", "max_length", "min_value", "max_value", "templates", "level",
            "generalization", "reasoning_order"}:
        raise ValueError("Unknown generator settings")
    seen_groups, seen_ids, prompts, turns = set(), set(), set(), {}
    for split in SPLITS:
        for task in tasks:
            count = 0
            for i in range(max(128, groups[split] * 20)):
                rows = generate_group(task, split, i, seed=seed, **options)
                group = required_text(rows[0]["group_id"], "group_id")
                ids, questions, histories = set(), set(), set()
                for row in rows:
                    msgs = row["messages"]
                    if (row["group_id"] != group or row["split"] != split or row["task"] != task
                            or type(row["level"]) is not int or not 1 <= row["level"] <= 5
                            or not msgs or len(msgs) % 2):
                        raise ValueError(f"Malformed group {group}")
                    ids.add(required_text(row["id"], "id"))
                    for j, m in enumerate(msgs):
                        if m["role"] != ("assistant" if j % 2 else "user"):
                            raise ValueError(f"Invalid speaker in {group}")
                        required_text(m["content"], "turn")
                        if j % 2 == 0:
                            questions.add(reward_question_key(m["content"]))
                    # No assistant labels in identity. Identical follow-ups are
                    # allowed within a split when histories distinguish them.
                    histories.add(tuple(prompt_key(m["content"]) for m in msgs[::2]))
                if len(ids) != len(rows) or len(histories) != len(rows):
                    raise ValueError(f"Duplicate identity or conflicting prompts in {group}")
                if (ids & seen_ids or group in seen_groups or histories & prompts
                        or any(turns.get(k, split) != split for k in questions)):
                    continue
                seen_groups.add(group)
                seen_ids.update(ids)
                turns.update(dict.fromkeys(questions, split))
                prompts.update(histories)
                yield rows, i - count
                count += 1
                if count == groups[split]:
                    break
            else:
                raise ValueError(f"Exhausted unique {split}/{task} groups at {count}. "
                                 "Increase input diversity or reduce the requested count.")


def _views(rows):
    """Keep held-out tasks out of training and open-ended judgements out of RLVR."""
    for r in rows:
        split, task = r["split"], r["task"]
        yield split + ".jsonl", r
        if split == "ood":
            continue
        messages = r["messages"]
        prompt, answer = messages[0]["content"], messages[-1]["content"]
        if task == "binding" and "links" in r:
            if len(messages) != 2:
                raise ValueError("Evidence offsets must belong to one prompt")
            yield f"evidence/{split}.jsonl", dict(prompt=prompt, answer=answer, links=r["links"],
                                                  group=r["group_id"], task=r["skill"])
        if split == "test":
            continue
        provenance = dict(group_id=r["group_id"], sample_id=r["id"])
        if task == "binding" and r["scoring"] == "exact":
            negative = next((x["messages"][-1]["content"] for x in rows
                             if x["messages"][-1]["content"] != answer), None)
            if not negative or len(messages) != 2 or prompt_key(negative) == prompt_key(answer):
                raise ValueError("Expected an unambiguous counterfactual negative")
            yield f"preference/{split}.jsonl", dict(prompt=prompt, chosen=answer, rejected=negative,
                                                     **provenance)
        reward = {}
        if r["scoring"] == "rubric":
            yield f"preference/{split}.jsonl", dict(prompt=messages[:-1], chosen=answer,
                                                     rejected=r["rejected"], **provenance)
            if not r["review_required"]:
                reward = dict(verifier="zh_rubric", environment=dict(task=task, rubric=r["rubric"]))
        elif r["scoring"] == "exact" and ("skills" not in r or answer == answer.strip()):
            # Native rollouts strip outer whitespace. Literal catalog answers that
            # require it remain in SFT and independent character-level evaluation.
            reward = dict(verifier="exact")
        elif r["scoring"] == "json" and task.startswith("specialist."):
            reward = dict(verifier="json")
        if reward:
            yield f"rlvr/{split}.jsonl", dict(messages=messages, split=split, **reward,
                                              difficulty=(r["level"] - 1) / 4, domain=task, **provenance)
        if task == "tool" and r.get("environment", {}).get("interactive"):
            # Agent stage must discover actions. Do not include the gold
            # trajectory or a precomputed observation in the starting history.
            # AgentVerifier expects the complete action array as its private reference.
            actions = [parse_training_row(m["content"]) for m in messages[1::2]]
            yield f"agent/{split}.jsonl", dict(prompt=prompt, answer=encode(actions).decode().strip(), split=split,
                                               verifier=r["verifier"], environment=r["environment"],
                                               **provenance)
        if task == "reasoning":
            yield f"reasoning/{split}.jsonl", dict(messages=messages, **provenance)


def publish(config, output):
    from contextlib import ExitStack

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging = Path(temp) / "dataset"
        files, digests, counts = {}, {}, Counter()
        stats = {s: defaultdict(Counter) for s in SPLITS}
        with ExitStack() as stack:
            for rows, retries in generate(config):
                row = rows[0]
                if "tracks" in config:
                    from .tracks import check_row
                    for item in rows:
                        check_row(item, config["tracks"])
                entry = stats[row["split"]][row["task"]]
                entry.update(groups=1, rows=len(rows))
                entry["duplicate_groups_skipped"] = retries
                if "specialist_course" in config:
                    entry[f'lesson_{row["lesson"]}/{row["selection"]}'] += 1
                for name, item in _views(rows):
                    if name not in files:
                        path = staging / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        files[name] = stack.enter_context(path.open("xb"))
                        digests[name] = sha256()
                    raw = encode(item)
                    files[name].write(raw)
                    digests[name].update(raw)
                    counts[name] += 1
        manifest = dict(format=FORMAT, version=VERSION, config=config, stats=stats, counts=counts,
                        files={name: d.hexdigest() for name, d in digests.items()})
        if "tracks" in config:
            from .tracks import REVISION
            revisions = {"tracks": REVISION}
        elif "specialist_course" in config:
            revisions = {"specialist_course": config["specialist_course"]}
        else:
            versions = GENERATOR_REVISIONS.copy()
            options = config.get("generator", {})
            if options.get("generalization"):
                versions.update(GENERALIZATION_REVISIONS)
            elif options.get("reasoning_order", "answer_first") != "answer_first":
                versions["reasoning"] = "zh-reason-v2-ordered"
            revisions = {task: versions[task] for task in config.get("tasks", TASKS) if task in versions}
        if revisions:
            manifest["generator_revisions"] = revisions
        (staging / "manifest.json").write_bytes(encode(manifest))
        staging.rename(output)
    return manifest


def source(root):
    root = Path(root).resolve()
    path = root / "manifest.json"
    if path.is_symlink():
        raise ValueError("Unexpected manifest link")
    return dict(id="zh", kind="zh", path=str(root), manifest_sha256=sha256(path.read_bytes()).hexdigest())


def manifest_kind(manifest):
    """Accept only the grouped format and the original standalone specialist exporter."""
    if manifest.get("format") == FORMAT and manifest["version"] == VERSION:
        if "tracks" in manifest.get("config", {}):
            from .tracks import REVISION, plan
            if manifest.get("generator_revisions") != {"tracks": REVISION}:
                raise ValueError("Unsupported tracks revision")
            plan(manifest["config"])
            return "tracks"
        return "grouped"
    from .specialists import VERSION as standalone
    if "format" not in manifest and manifest.get("version") == standalone:
        return "specialists"
    raise ValueError("Unsupported Chinese curriculum version")


def training_rows(src, split):
    """Bind the same manifest for replay, training admission and cross-stage audit."""
    if split not in ("train", "dev"):
        raise ValueError("Sealed evaluation split cannot be used in SFT")
    root = Path(src["path"]).resolve()
    path = root / "manifest.json"
    raw = path.read_bytes()
    if path.is_symlink() or sha256(raw).hexdigest() != src["manifest_sha256"]:
        raise ValueError("Chinese curriculum manifest changed")
    manifest = parse_training_row(raw)
    kind = manifest_kind(manifest)
    schedule = None
    if "specialist_course" in manifest.get("config", {}):
        from .specialists.course import REVISION, check_row, plan
        if manifest.get("generator_revisions") != {"specialist_course": REVISION}:
            raise ValueError("Unsupported specialist course revision")
        schedule = plan(manifest["config"])
    path = root / (split + ".jsonl")
    data = path.read_bytes()
    if path.is_symlink() or sha256(data).hexdigest() != manifest["files"][path.name]:
        raise ValueError(f"Changed {split} data")
    projected = []
    for line in data.splitlines():
        r = parse_training_row(line)
        if r["split"] != split:
            raise ValueError("Invalid split or task")
        if kind == "tracks":
            from .tracks import check_row as check_track
            check_track(r, manifest["config"]["tracks"])
        elif kind == "specialists":
            from .specialists import TASKS as families
            if (r["task"] not in families or r["task_family"] != r["task"]
                    or (r["task"] not in manifest["config"]["tasks"]
                        and not (r["task"] == "code" and "code_source" in manifest["config"]))):
                raise ValueError("Unknown standalone specialist")
        elif schedule is not None:
            check_row(r, schedule, split)
        elif r["task"] not in TASKS:
            raise ValueError("Invalid split or task")
        projected.append(dict(messages=r["messages"], group_id=r["group_id"], sample_id=r["id"],
                              difficulty=r["level"], task=r["task"], domain=r["skill"], split=split))
    if not projected or len(projected) != manifest["counts"][path.name]:
        raise ValueError(f"Invalid size for {split}")
    return projected
