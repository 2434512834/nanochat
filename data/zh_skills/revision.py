"""Critique constrained Chinese rewrites without training on an unverified draft."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import FileLock

from nanochat.training_routes.admission import read_jsonl_snapshot, required_text
from .core import dialogue
from .prompt_io import dump
from .publish import encode, source, training_rows
from .zh_text import _DEGREES, _PREFERENCES


def _parse_request(prompt, skill):
    """The critic sees only the public request. Reject unsupported instructions."""
    command, _, sentence = prompt.partition("\n原文：")
    concise = skill == "fact_concise"
    for action, origin, *objects in _PREFERENCES:
        for i, (attribute, noun) in enumerate(objects):
            remove = origin if concise else origin + attribute
            level = "简洁" if concise else "精炼"
            if command != f"{level}改写，只删除“{remove}”，其他字和标点照抄。":
                continue
            for degree in _DEGREES:
                suffix = f"{degree}{action}{origin}{attribute}{noun}。"
                if sentence.endswith(suffix):
                    subject = sentence.removesuffix(suffix)
                    if re.fullmatch(r"[一-鿿]{2,3}", subject):
                        return (subject, degree, action, attribute if concise else "", noun,
                                objects[1-i][1], sentence.replace(remove, "", 1))
    raise ValueError("Unsupported rewrite request")


def _review(row, draft, index):
    request, reference = row["messages"]
    if request["role"] != "user" or reference["role"] != "assistant":
        raise ValueError("Expected a single rewrite request")
    who, degree, verb, attribute, noun, other, revision = _parse_request(request["content"], row["domain"])
    if draft is None:
        # Rotate single and joint corruptions across both editing levels.
        draft = (
            f"我{degree}{verb}{attribute}{noun}。",
            f"{who}喜欢{verb}{attribute}{noun}。",
            f"我喜欢{verb}{attribute}{noun}。",
            f"{who}{degree}{verb}{noun if attribute else other}。",
        )[(index + index // 4) % 4]
    # Only known literal substitutions are negative labels. Free paraphrases
    # and appended text go to manual review, even if all protected words occur.
    match = re.fullmatch(f"({who}|我)({degree}|喜欢){verb}({attribute})?({noun}|{other})。", draft)
    result = dict(sample_id=row["sample_id"], group_id=row["group_id"], draft=draft)
    if not match:
        return dict(**result, status="review_required")
    labels = ("主语改变", "喜好程度或肯否改变", "修饰语丢失", "宾语改变")
    expected = (who, degree, attribute, noun)
    issues = [name for name, value, target in zip(labels, match.groups(""), expected, strict=True)
              if value != target]
    # Independent admission: compare the source deletion with the original
    # frozen training target, then verify all retained slots and punctuation.
    if revision != reference["content"] or revision != f"{who}{degree}{verb}{attribute}{noun}。":
        raise ValueError("Revision failed independent reference check")
    if not issues:
        return dict(**result, status="already_correct")
    return dict(**result, status="admitted", critique=issues, revision=revision)


def _examples(row, review):
    prompt = row["messages"][0]["content"]
    draft, revised = review["draft"], review["revision"]
    provenance = dict(group_id=row["group_id"], parent_id=row["sample_id"], split="train")
    task = (f"{prompt}\n草稿：{draft}\n核对主语、喜好程度、肯否、动作、宾语和修饰语。"
            "只给JSON对象，critique列出错误，revision给出修订后的完整句子。")
    answer = dump(dict(critique=review["critique"], revision=revised))
    yield "critique", dict(**provenance, messages=dialogue([task, answer]))
    yield "rft", dict(**provenance, messages=dialogue([prompt, revised]))
    yield "dpo", dict(**provenance, prompt=prompt, chosen=revised, rejected=draft)


def publish_revisions(root, output, candidates=None):
    """Bind to train only. An optional JSONL supplies one draft per selected sample."""
    src = source(root)
    cases = {}
    for row in training_rows(src, "train"):
        if row["task"] == "language" and row["domain"] in ("fact_concise", "fact_refined"):
            if row["sample_id"] in cases:
                raise ValueError("Duplicate rewrite sample")
            cases[row["sample_id"]] = row
    if not cases:
        raise ValueError("Expected a generalization curriculum with language rewrites")
    drafts = dict.fromkeys(cases)
    digest = None
    if candidates is not None:
        raw = Path(candidates).read_bytes()
        digest = sha256(raw).hexdigest()
        drafts = {}
        for item in read_jsonl_snapshot(raw, candidates):
            sample = required_text(item.get("sample_id"), "sample_id")
            if set(item) != {"sample_id", "response"} or sample not in cases or sample in drafts:
                raise ValueError("Expected a unique training rewrite sample and response")
            drafts[sample] = required_text(item["response"], "response")
        if not drafts:
            raise ValueError("Empty draft list")

    views = {"reviews": [], "critique": [], "rft": [], "dpo": []}
    for index, (key, draft) in enumerate(drafts.items()):
        row = cases[key]
        review = _review(row, draft, index)
        views["reviews"].append(review)
        if review["status"] == "admitted":
            for name, example in _examples(row, review):
                views[name].append(example)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage = Path(temp) / "dataset"
        stage.mkdir()
        manifest = dict(format="zh-revision-v1", manifest_sha256=src["manifest_sha256"],
                        candidates_sha256=digest, synthetic=candidates is None,
                        verdicts=Counter(r["status"] for r in views["reviews"]), files={}, counts={})
        for view, items in views.items():
            if items:
                name = view + ".jsonl"
                raw = b"".join(map(encode, items))
                (stage / name).write_bytes(raw)
                manifest["files"][name] = sha256(raw).hexdigest()
                manifest["counts"][name] = len(items)
        (stage / "manifest.json").write_bytes(encode(manifest))
        training_rows(src, "train")  # Recheck the bound manifest and data before publication.
        if candidates is not None and sha256(Path(candidates).read_bytes()).hexdigest() != digest:
            raise ValueError("Draft file changed")
        stage.rename(output)
    return manifest
