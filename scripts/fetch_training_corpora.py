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
TINY = "caiwangzsnm/tinybrain-dataset"
WIKI = "AI-ModelScope/wikipedia-cn-20230720-filtered"
COIG = "m-a-p/COIG-CQIA"
KD = "OmniData/KdConv"

# Each remote path has exactly one destination. Do not include both COIG-full and its components.
FILES = {
    TINY: {"pretrain_nano.parquet": "base/tinybrain/pretrain_nano.parquet"},
    WIKI: {"wikipedia-cn-20230720-filtered.jsonl": "base/wiki/wikipedia-cn-20230720-filtered.jsonl"},
    COIG: {"COIG-CQIA-full.jsonl": "sft/coig/COIG-CQIA-full.jsonl"},
    KD: {f"raw/KdConv/data/{domain}/{name}.json":
         f"{'knowledge' if name.startswith('kb_') else 'sft'}/kdconv/{domain}/{name}.json"
         for domain in ("film", "music", "travel") for name in ("train", "dev", "test", f"kb_{domain}")},
}
PROFILES = ("legacy",)


def inventory(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown corpus profile: {profile}")
    return FILES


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
                or job["size"] >= 3_000_000_000):
            raise ValueError(f"invalid source metadata for {key}")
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
