"""Offline builds using trusted task commands and ephemeral source snapshots."""
import hashlib
import os
import re
from pathlib import Path
import subprocess
import tempfile

from .sandbox import check_runtime


def permitted(name, scope):
    return any(name == p or name.startswith(p + "/") for p in scope)


def bundle_digest(root, index=None):
    """Hash a curated plain-file tree, including executable bits."""
    digest = hashlib.sha256()
    for item in sorted(root.rglob("*")):
        if item.is_symlink() or item.name == ".git" or item.name.startswith(".env"):
            raise ValueError("Unsafe bundle entry")
        if item.is_dir():
            continue
        if not item.is_file():
            raise ValueError("Only regular files are supported")
        digest.update(item.relative_to(root).as_posix().encode() + bytes([0]))
        digest.update(bytes([bool(item.stat().st_mode & 0o111)]))
        with item.open("rb") as stream:
            contents = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                contents.update(chunk)
            digest.update(contents.digest())
            if index is not None and item.is_relative_to(root/"project"):
                index[item.relative_to(root/"project").as_posix()] = (stream.tell(), contents.digest())
    return digest.hexdigest()


def bundle_mount(spec, files, *, index=None):
    key = spec.get("bundle")
    if key is None:
        return []
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Expected bundle SHA-256")
    store = Path(os.environ["NANOCHAT_BUILD_BUNDLES"]).resolve(strict=True)
    root = store/key
    if root.is_symlink() or not root.is_dir() or bundle_digest(root, index) != key:
        raise ValueError("Missing or modified build bundle")
    for name in files:
        project = root/"project"
        dest = project/name
        if "overlay" in spec:
            if not permitted(name, spec["overlay"]) or dest.is_dir():
                raise ValueError("Outside editable scope")
            if dest.is_file():
                continue
        if dest.exists() or any(p.is_file() for p in dest.parents if p.is_relative_to(project)):
            raise ValueError("Keep editable sources outside the immutable bundle")
    return ["--ro-bind",str(root),"/bundle"]


def command(spec):
    setup = spec.get("setup", [])
    if not isinstance(setup, list) or len(setup) > 16:
        raise ValueError("Expected at most 16 setup commands")
    for step in setup:
        command({"argv":step})
    argv = spec["argv"]
    if not isinstance(argv,list) or not argv or len(argv)>128 or not all(
            isinstance(x,str) and len(x)<4096 and "\0" not in x for x in argv):
        raise ValueError("Invalid repository command")
    if argv[0] not in ("make","gcc","g++","python3","cmake","ctest","ninja","cargo","go","node","npm","javac","java","mvn","gradle","pytest"):
        raise ValueError("Use an installed offline build tool")
    if sum(len(value.encode()) + 1 for step in [*setup,argv] for value in step) > 65536:
        raise ValueError("Repository command arguments exceed 64 KiB")
    return argv


def build(files, spec):
    from .tools import check_files
    check_runtime()
    check_files(files, repository=True)
    argv = command(spec)
    mounts = bundle_mount(spec, files)
    large = bool(mounts)
    prepare = 'mkdir /tmp/work; '
    if large:
        prepare += 'if [ -d /bundle/project ]; then cp -R /bundle/project/. /tmp/work/; fi; '
    prepare += 'cp -R /input/. /tmp/work/; cd /tmp/work; '
    # Only positional references are added to the shell script, never task text.
    prefix = []
    for index, step in enumerate(spec.get("setup", []), 1):
        refs = " ".join('"$' + "{" + str(i) + '}"' for i in range(1,len(step)+1))
        prepare += (f'if ! {refs} > /tmp/setup.log 2>&1; then '
                    f'echo "setup {index} failed"; tail -c 2400 /tmp/setup.log; exit 1; fi; '
                    f'shift {len(step)}; ')
        prefix.extend(step)
    prepare += 'exec "$@"'
    # No mounts of the host working tree, credentials, home or writable host paths.
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as log:
        for key, text in files.items():
            if any(str(parent) in files for parent in Path(key).parents):
                raise ValueError("Conflicting file and directory names")
            path = Path(root)/key
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text,encoding="utf8")
        args = ["/usr/bin/bwrap","--unshare-all","--unshare-user","--disable-userns",
                "--new-session","--die-with-parent","--clearenv","--cap-drop","ALL",
                "--ro-bind","/usr","/usr","--symlink","usr/bin","/bin",
                "--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64",
                "--dev","/dev","--proc","/proc","--ro-bind",root,"/input",
                *mounts, "--size",str((2048 if large else 128)*1024**2),"--tmpfs","/tmp","--chdir","/tmp",
                "--setenv","PYTHONPATH","/bundle/python","--setenv","PIP_NO_INDEX","1",
                "--setenv","npm_config_offline","true","--setenv","NODE_PATH","/bundle/node_modules",
                "--setenv","CPLUS_INCLUDE_PATH","/bundle/include","--setenv","LIBRARY_PATH","/bundle/lib",
                "--setenv","PKG_CONFIG_PATH","/bundle/lib/pkgconfig",
                "--setenv","CMAKE_PREFIX_PATH","/bundle","--setenv","GOPROXY","off",
                "--setenv","PATH","/bundle/bin:/usr/bin:/bin","--setenv","HOME","/tmp",
                "--setenv","LANG","C.UTF-8","--setenv","CARGO_NET_OFFLINE","true",
                "/usr/bin/prlimit","--cpu=120" if large else "--cpu=10",
                "--as=4294967296" if large else "--as=1073741824","--nproc=64",
                "--nofile=128","--core=0","--fsize=268435456" if large else "--fsize=16777216","--",
                "/bin/sh","-ec",prepare,"runner",*prefix,*argv]
        try:
            result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=150 if large else 15,close_fds=True)
        except subprocess.TimeoutExpired:
            return dict(passed=False, output="Build timed out")
        log.seek(0,os.SEEK_END)
        size = log.tell()
        log.seek(max(0,size-3072))
        output = log.read().decode("utf8",errors="replace")
        ok = result.returncode == 0 and ("expected" not in spec or
                                          (size<=3072 and output.strip()==spec["expected"]))
        return dict(passed=ok,output=output,exit_code=result.returncode)

