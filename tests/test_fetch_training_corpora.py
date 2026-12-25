"""Exercise the ModelScope transfer and inventory contracts without a network."""
from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from scripts import fetch_training_corpora as hub


DATA = b"abcdef"


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected HTTP request")

    monkeypatch.setattr(hub.requests, "get", no_network)
    monkeypatch.setattr(hub.time, "sleep", lambda _: None)


@pytest.fixture
def job():
    name, relative = next(iter(hub.FILES[hub.TINY].items()))
    return dict(repo=hub.TINY, name=name, relative=relative, revision="a" * 40,
                size=len(DATA), sha256=sha256(DATA).hexdigest())


def respond(monkeypatch, status, body, **headers):
    calls = []

    def request(url, **kwargs):
        calls.append(kwargs)
        return nullcontext(SimpleNamespace(status_code=status, headers=headers,
                                           raise_for_status=lambda: None,
                                           iter_content=lambda size: iter([body])))

    monkeypatch.setattr(hub.requests, "get", request)
    return calls


@pytest.mark.parametrize("status,body", [(206, DATA[2:]), (200, DATA)])
def test_resume_or_restart(tmp_path, monkeypatch, job, status, body):
    target = tmp_path / job["relative"]
    target.parent.mkdir(parents=True)
    part = hub.partial(target)
    part.write_bytes(DATA[:2])
    headers = {"Content-Length": str(len(body))}
    if status == 206:
        headers["Content-Range"] = "bytes 2-5/6"
    calls = respond(monkeypatch, status, body, **headers)
    hub.fetch(tmp_path, job)
    assert target.read_bytes() == DATA and not part.exists()
    assert len(calls) == 1 and calls[0]["headers"]["Range"] == "bytes=2-"
    assert calls[0]["params"] == {"Revision": job["revision"], "FilePath": job["name"]}


@pytest.mark.parametrize("headers", [{"Content-Range": "bytes 0-3/6"},
                                     {"Content-Range": "bytes 2-5/6", "Content-Length": "5"}])
def test_bad_resume_headers_preserve_partial(tmp_path, monkeypatch, job, headers):
    part = tmp_path / "test.part"
    part.write_bytes(DATA[:2])
    respond(monkeypatch, 206, DATA[2:], **headers)
    with pytest.raises(ValueError):
        hub.receive(job, part)
    assert part.read_bytes() == DATA[:2]


def test_bad_digest_never_published(tmp_path, monkeypatch, job):
    target = tmp_path / job["relative"]
    respond(monkeypatch, 200, b"broken")
    with pytest.raises(ValueError, match="SHA256"):
        hub.fetch(tmp_path, job)
    assert not target.exists() and not hub.partial(target).exists()
    assert list(target.parent.glob("*.part.bad-*"))


def test_offline_verifies_disk_without_repairing_or_promoting_partial(tmp_path, monkeypatch, job):
    monkeypatch.setattr(hub, "FILES", {job["repo"]: {job["name"]: job["relative"]}})
    (tmp_path / "sources.json").write_text(json.dumps([job]))
    path = tmp_path / job["relative"]
    path.parent.mkdir(parents=True)
    hub.partial(path).write_bytes(DATA)
    with pytest.raises(FileNotFoundError):
        hub.run(tmp_path, offline=True)
    path.write_bytes(b"broken")
    for offline in (True, False):
        with pytest.raises(ValueError, match="SHA256"):
            hub.fetch(tmp_path, job, offline)
        assert path.read_bytes() == b"broken"
    path.write_bytes(DATA)
    hub.run(tmp_path, offline=True)


def test_offline_requires_full_inventory(tmp_path, job):
    (tmp_path / "sources.json").write_text(json.dumps([job]))
    with pytest.raises(ValueError, match="incomplete inventory"):
        hub.run(tmp_path, offline=True)
    with pytest.raises(ValueError, match="duplicate"):
        hub.validate(tmp_path, [job, job])


@pytest.mark.parametrize("patch", [dict(relative="../escape"), dict(revision="master"),
                                   dict(size=True), dict(size=0), dict(sha256="g" * 64)])
def test_inventory_metadata(tmp_path, job, patch, monkeypatch):
    monkeypatch.setattr(hub, "FILES", {job["repo"]: {job["name"]: job["relative"]}})
    with pytest.raises(ValueError):
        hub.validate(tmp_path, [{**job, **patch}])


def test_author_pin_and_symlink_guard(tmp_path, job):
    name, relative = next(iter(hub.FILES[hub.MINI].items()))
    with pytest.raises(ValueError, match="author hash"):
        hub.validate(tmp_path, [dict(job, repo=hub.MINI, name=name, relative=relative)])
    path = tmp_path / job["relative"]
    path.parent.mkdir(parents=True)
    hub.partial(path).symlink_to(tmp_path / "unrelated")
    with pytest.raises(ValueError, match="symlinks"):
        hub.validate(tmp_path, [job])


def test_partial_must_not_alias_an_existing_corpus(tmp_path, job):
    source = tmp_path / "preserved.jsonl"
    source.write_bytes(DATA[:2])
    part = hub.partial(tmp_path / job["relative"])
    part.parent.mkdir(parents=True)
    part.hardlink_to(source)
    with pytest.raises(ValueError, match="private regular file"):
        hub.validate(tmp_path, [job])
    assert source.read_bytes() == DATA[:2]
