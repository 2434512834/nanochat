"""Linux byte leases shared by Base and stage rings in the same user/IPC namespace."""
import os
from pathlib import Path
import tempfile

from .prefetch import memory_limits, ring_capacity


def limits():
    ranks = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", 1)))
    if ranks < 1:
        raise ValueError("Expected a positive local world size")
    total, _ = memory_limits()
    return ring_capacity(total, 1), ring_capacity(total, ranks)


class Budget:
    """A locked sparse file records reserved bytes. Crashed owners lose their locks."""
    directory = Path("/dev/shm") / f"nanochat-prefetch-{os.getuid()}" if hasattr(os, "getuid") else None

    def __init__(self, owner=None):
        import fcntl
        self.global_limit, self.rank_limit = limits()
        self.owner = str(owner or os.getpid())
        self.directory = type(self).directory  # Carry the exact lease directory into the Base worker.
        self.directory.mkdir(mode=0o700, exist_ok=True)
        stat = self.directory.lstat()
        if (self.directory.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077):
            raise RuntimeError("Unsafe prefetch accounting directory")
        self.lock = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.reserved = 0
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            self.fd, self.path = tempfile.mkstemp(dir=self.directory, prefix=self.owner+"-")
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        finally:
            fcntl.flock(self.lock, fcntl.LOCK_UN)

    def resize(self, needed):
        import fcntl
        if needed < 0 or needed > self.rank_limit:
            return False
        # Amortize directory scans during sustained prefetch. Slack is charged too.
        quantum = 2**20
        if needed <= self.reserved:
            if needed == 0 or self.reserved - needed >= 2 * quantum:
                os.ftruncate(self.fd, needed)
                self.reserved = needed
            return True
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            local = total = 0
            for other in self.directory.iterdir():
                if str(other) == self.path:
                    continue
                with other.open("rb") as stream:
                    try:
                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        size = os.fstat(stream.fileno()).st_size
                        total += size
                        if other.name.startswith(self.owner+"-"):
                            local += size
                    else:
                        other.unlink()
            maximum = min(self.global_limit - total, self.rank_limit - local)
            if needed > maximum:
                return False
            self.reserved = min(maximum, (needed+quantum-1)//quantum*quantum)
            os.ftruncate(self.fd, self.reserved)
            return True
        finally:
            fcntl.flock(self.lock, fcntl.LOCK_UN)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            os.unlink(self.path)
        finally:
            os.close(self.fd)
            os.close(self.lock)
