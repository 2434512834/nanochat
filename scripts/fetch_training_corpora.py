"""Fetch a bounded ModelScope selection into a new root, or verify it fully offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import time

from filelock import FileLock
import requests

from data.parquet.quality import sha256_file


HUB = "https://www.modelscope.cn/api/v1/datasets/"
MINI = "gongjy/minimind_dataset"
TINY = "caiwangzsnm/tinybrain-dataset"
WIKI = "AI-ModelScope/wikipedia-cn-20230720-filtered"
COIG = "m-a-p/COIG-CQIA"
KD = "OmniData/KdConv"

# Each remote path has exactly one destination. Do not include both COIG-full and its components.
FILES = {
    MINI: {"pretrain_t2t_mini.jsonl": "base/minimind/pretrain_t2t_mini.jsonl",
           "sft_t2t_mini.jsonl": "sft/minimind/sft_t2t_mini.jsonl",
           "dpo.jsonl": "dpo/minimind/dpo.jsonl", "agent_rl.jsonl": "agent_rl/minimind/agent_rl.jsonl"},
    TINY: {"pretrain_nano.parquet": "base/tinybrain/pretrain_nano.parquet"},
    WIKI: {"wikipedia-cn-20230720-filtered.jsonl": "base/wiki/wikipedia-cn-20230720-filtered.jsonl"},
    COIG: {"COIG-CQIA-full.jsonl": "sft/coig/COIG-CQIA-full.jsonl"},
    KD: {f"raw/KdConv/data/{domain}/{name}.json":
         f"{'knowledge' if name.startswith('kb_') else 'sft'}/kdconv/{domain}/{name}.json"
         for domain in ("film", "music", "travel") for name in ("train", "dev", "test", f"kb_{domain}")},
}
# Lock the author-published MiniMind files independently of ModelScope metadata.
PINS = {
    "agent_rl.jsonl": "cb96bcc8096aecc5eccaab858f75d5ace1dc22da2302c2230457e29744a761ab",
    "dpo.jsonl": "ee934a8a455ccc99d1334d63e1254dd1d64f497fd067cfcbb71e3043f5b46768",
    "pretrain_t2t_mini.jsonl": "6dd6716c84ab36897bdbfc7f88e04f4441c48c1ab7ecee88ce0b0e7d4685560c",
    "sft_t2t_mini.jsonl": "abb1e76b2056e14728beb78db96b7b3c491a0bef1ed3e34a9b381b28f29fa518",
    "pretrain_t2t.jsonl": "31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d",
    "sft_t2t.jsonl": "b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79",
    "rlaif.jsonl": "8c6634db971fa34b0217f7db4f7c30684f57d20bbb771eb717f1b5aeacb089ba",
    "agent_rl_math.jsonl": "5f2f6f8e90d8d5c698561b7540ec8b4bc8cb0a568e329cd4e7fc4d378ccd60cb",
}

SIZES = {
    "pretrain_t2t_mini.jsonl": 1_241_043_656, "sft_t2t_mini.jsonl": 1_739_201_170,
    "pretrain_t2t.jsonl": 8_275_074_893, "sft_t2t.jsonl": 14_096_018_369,
    "dpo.jsonl": 53_653_322, "rlaif.jsonl": 23_754_740,
    "agent_rl.jsonl": 82_036_930, "agent_rl_math.jsonl": 18_372_683,
}
PROFILES = ("legacy", "minimind-mini", "minimind-full")


def inventory(profile):
    if profile == "legacy":
        return FILES
    if profile == "minimind-mini":
        return {MINI: {name: dest for name, dest in FILES[MINI].items() if name.endswith("_mini.jsonl")}}
    if profile == "minimind-full":
        return {MINI: {
            "pretrain_t2t.jsonl": "base/minimind/pretrain_t2t.jsonl",
            "sft_t2t.jsonl": "sft/minimind/sft_t2t.jsonl",
            "dpo.jsonl": FILES[MINI]["dpo.jsonl"],
            "rlaif.jsonl": "rlaif/minimind/rlaif.jsonl",
            "agent_rl.jsonl": FILES[MINI]["agent_rl.jsonl"],
            "agent_rl_math.jsonl": "agent_rl/minimind/agent_rl_math.jsonl",
        }}
    raise ValueError(f"Unknown corpus profile: {profile}")


def plan(profile="legacy"):
    jobs = []
    for repo, files in inventory(profile).items():
        response = requests.get(HUB + repo + "/repo/tree", timeout=(12, 45), params={
            "Revision": "master", "Recursive": "true", "PageNumber": 1, "PageSize": 100, "Root": ""})
        response.raise_for_status()
        entries = {row["Path"]: row for row in response.json()["Data"]["Files"] if row["Type"] == "blob"}
        for name, relative in files.items():
            entry = entries[name]
            jobs.append(dict(repo=repo, name=name, relative=relative, revision=entry["Revision"],
                             size=entry["Size"], sha256=entry["Sha256"]))
    return jobs


def validate(root, jobs, profile="legacy"):
    files = inventory(profile)
    expected = {(repo, name) for repo, names in files.items() for name in names}
    for job in jobs:
        key = job["repo"], job["name"]
        if key not in expected or job["relative"] != files[key[0]][key[1]]:
            raise ValueError("unknown or duplicate file")
        expected.remove(key)
        if (not re.fullmatch("[a-f0-9]{40}", job["revision"]) or
                not re.fullmatch("[a-f0-9]{64}", job["sha256"]) or
                type(job["size"]) is not int or job["size"] <= 0
                or (key[0] != MINI and job["size"] >= 3_000_000_000)):
            raise ValueError(f"invalid source metadata for {key}")
        if key[0] == MINI and job["sha256"] != PINS[key[1]]:
            raise ValueError(f"MiniMind author hash differs for {key[1]}")
        if key[0] == MINI and job["size"] != SIZES[key[1]]:
            raise ValueError(f"MiniMind author file size differs for {key[1]}")
        dest = root / job["relative"]
        part = partial(dest)
        if dest.resolve() != dest or part.is_symlink():
            raise ValueError("destination may not follow symlinks")
        if part.exists() and (not part.is_file() or part.stat().st_nlink != 1):
            raise ValueError("partial file must be a private regular file")
    if expected:
        raise ValueError("incomplete inventory")


def partial(path):
    return path.with_name(path.name + ".part")


def verify(path, job):
    if path.stat().st_size != job["size"] or sha256_file(path) != job["sha256"]:
        raise ValueError(f"size or SHA256 mismatch for {job['relative']}")


def resolve_minimind_training_sources(root, profile, *, include_rlaif=False):
    """Verify and select the requested training inputs in the flat or download layout."""
    if profile not in ("minimind-mini", "minimind-full"):
        raise ValueError(f"Unknown MiniMind training corpus profile: {profile}")
    root = Path(root).resolve(strict=True)
    files = {name: path for name, path in inventory(profile)[MINI].items()
             if path.startswith(("base/", "sft/"))}
    if include_rlaif:
        files["rlaif.jsonl"] = inventory("minimind-full")[MINI]["rlaif.jsonl"]
    manifest = root / "sources.json"
    if manifest.is_symlink():
        raise ValueError("unexpected inventory link")
    entries = json.loads(manifest.read_bytes()) if manifest.exists() else []
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("invalid MiniMind source manifest")
    selected = {}
    for name, layered in files.items():
        entries_for_name = [entry for entry in entries if entry.get("repo") == MINI and entry.get("name") == name]
        if len(entries_for_name) > 1:
            raise ValueError(f"duplicate MiniMind source manifest entry for {name}")
        entry = entries_for_name[0] if entries_for_name else {}
        preferred = entry.get("relative", layered)
        if entry and (preferred not in (name, layered) or entry.get("size") != SIZES[name]
                      or entry.get("sha256") != PINS[name]
                      or not re.fullmatch(r"[a-f0-9]{40}", str(entry.get("revision")))):
            raise ValueError(f"invalid MiniMind source manifest entry for {name}")
        candidates = [root / relative for relative in (name, layered)
                      if (root / relative).exists() or (root / relative).is_symlink()]
        if not candidates:
            raise FileNotFoundError(f"Missing MiniMind training input {name} under {root}")
        for path in candidates:
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"MiniMind training input must be a regular file: {path}")
            verify(path, {"size": SIZES[name], "sha256": PINS[name], "relative": str(path)})
        selected[layered.split("/", 1)[0]] = root / preferred if root / preferred in candidates else candidates[0]
    return selected


def receive(job, part):
    offset = part.stat().st_size if part.exists() else 0
    total = job["size"]
    if offset >= total:
        return
    url = HUB + job["repo"] + "/repo"
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(url, params={"Revision": job["revision"], "FilePath": job["name"]},
                      headers=headers, timeout=(15, 90), stream=True) as response:
        response.raise_for_status()
        if response.status_code == 206:
            if response.headers.get("Content-Range") != f"bytes {offset}-{total-1}/{total}":
                raise ValueError("server returned a different range")
        elif response.status_code == 200:
            offset = 0  # A server ignoring Range must never append to the partial file.
        else:
            raise ValueError("unexpected HTTP status")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != total - offset:
            raise ValueError("unexpected response size")
        with part.open("ab" if offset else "wb") as stream:
            for block in response.iter_content(1024 * 1024):
                if stream.tell() + len(block) > total:
                    raise ValueError("oversized download")
                stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
            if stream.tell() != total:
                raise IOError("short response")


def fetch(root, job, offline=False):
    target = root / job["relative"]
    part = partial(target)
    if offline or target.exists():
        verify(target, job)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"DOWNLOADING {job['relative']} {job['size']}", flush=True)
        for attempt in range(5):
            try:
                receive(job, part)
                verify(part, job)
                break
            except (requests.RequestException, OSError, ValueError) as exc:
                if part.exists() and part.stat().st_size >= job["size"]:
                    part.rename(part.with_name(part.name + f".bad-{time.time_ns()}"))
                print(f"RETRY {job['relative']} {type(exc).__name__} {attempt+1}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if target.exists():
            raise FileExistsError(target)
        part.rename(target)
    print(f"VERIFIED {job['relative']} {job['size']} {job['sha256']}", flush=True)


def run(root, offline=False, workers=3, profile="legacy"):
    root = Path(root).resolve()
    if not offline:
        root.mkdir(parents=True, exist_ok=True)
    path = root / "sources.json"
    if not 1 <= workers <= 6:
        raise ValueError("use 1 to 6 workers")
    with FileLock(str(root) + ".fetch.lock", timeout=0):
        if path.is_symlink():
            raise ValueError("unexpected inventory link")
        if offline or path.exists():
            jobs = json.loads(path.read_bytes())
            validate(root, jobs, profile)
        else:
            jobs = plan(profile)
            validate(root, jobs, profile)
            tmp = root / f".sources-{time.time_ns()}"
            with tmp.open("x", encoding="utf8") as stream:
                json.dump(jobs, stream, indent=2)
            tmp.rename(path)
        if not offline:
            needed = 0
            for job in jobs:
                target = root / job["relative"]
                part = partial(target)
                if not target.exists():
                    needed += job["size"] - (part.stat().st_size if part.exists() and
                                             part.stat().st_size < job["size"] else 0)
            if shutil.disk_usage(root).free < needed + 2 * 1024**3:
                raise OSError(f"need {needed} candidate bytes plus 2 GiB reserve")
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(fetch, root, j, offline) for j in jobs]
            for future in futures:
                future.result()
    print("PASS", len(jobs), "files", sum(j["size"] for j in jobs), "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--profile", choices=PROFILES, default="legacy")
    args = parser.parse_args()
    run(args.root, args.offline, args.workers, args.profile)
