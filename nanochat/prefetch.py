"""Linux Base training prefetch. Only the consumer's replay state is durable."""
import mmap
import os
import pickle
import select
import struct
import subprocess
import sys
import traceback
from collections import deque
from contextlib import ExitStack, redirect_stdout
from pathlib import Path

DEFAULT_BATCHES = 16
HEADER = struct.Struct("<Q")
DIRECT = b"ncdirect"
SUPPORTED = sys.platform == "linux" and all(
    hasattr(os, name) for name in ("memfd_create", "eventfd", "eventfd_read", "eventfd_write", "EFD_SEMAPHORE")
)


def low_watermark(high):
    """Stop before fetching another item at high, then drain to one quarter."""
    if type(high) is not int or not 1 <= high <= 256:
        raise ValueError("Prefetch queue depth must be between 1 and 256")
    return min(high - 1, max(1, high // 4))


def memory_limits():
    """Physical RAM and available bytes, respecting Linux cgroup limits."""
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value, *_ = line.split()
        info[name] = int(value) * 1024
    total, available = info["MemTotal:"], info["MemAvailable:"]
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controls, path = line.split(":", 2)
        if controls and "memory" not in controls.split(","):
            continue
        base = root / "memory" if controls else root
        limit, used = (("memory.limit_in_bytes", "memory.usage_in_bytes") if controls
                       else ("memory.max", "memory.current"))
        folder = (base / path.lstrip("/")).resolve()
        if not folder.is_relative_to(base):
            folder = base
        while folder.is_relative_to(base):
            try:
                cap = int((folder / limit).read_text())
                usage = int((folder / used).read_text())
            except (OSError, ValueError):
                pass  # Unlimited or not mounted in this namespace.
            else:
                total = min(total, cap)
                available = min(available, max(0, cap - usage))
            folder = folder.parent
    return total, min(total, available)


def ring_capacity(total, local_ranks):
    if local_ranks < 1:
        raise ValueError("Expected a positive local world size")
    return total * 4 // (5 * local_ranks)


class Ring:
    """Single writer and reader with private offsets and byte-based flow control."""
    def __init__(self, mapping):
        self.buf = mapping
        self.pos = 0

    def write(self, data):
        first = min(len(data), len(self.buf) - self.pos)
        self.buf[self.pos:self.pos + first] = data[:first]
        self.buf[:len(data) - first] = data[first:]
        self.pos = (self.pos + len(data)) % len(self.buf)

    def frame_size(self, length):
        # Whole pages can be returned to shmem as soon as a record is consumed.
        size = HEADER.size + length
        if len(self.buf) % mmap.PAGESIZE == 0:
            return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        return size

    def put(self, data):
        start = self.pos
        self.write(HEADER.pack(len(data)))
        self.write(data)
        self.pos = (start + self.frame_size(len(data))) % len(self.buf)

    def pop(self):
        start = self.pos
        length, = HEADER.unpack(self.read(HEADER.size))
        size = self.frame_size(length)
        if size > len(self.buf):
            raise RuntimeError("Corrupt prefetch frame")
        data = self.read(length)
        self.pos = (start + size) % len(self.buf)
        self.discard(start, size)
        return data, size

    def discard(self, start, size):
        # Reclaim complete pages only. Border pages may hold adjacent records.
        page = mmap.PAGESIZE
        first = min(size, len(self.buf) - start)
        for offset, length in ((start, first), (0, size-first)):
            lo = (offset + page - 1) // page * page
            hi = (offset + length) // page * page
            if hi > lo:
                self.buf.madvise(mmap.MADV_REMOVE, lo, hi-lo)

    def read(self, size):
        if size > len(self.buf):
            raise RuntimeError("Corrupt prefetch record length")
        first = min(size, len(self.buf) - self.pos)
        data = self.buf[self.pos:self.pos + first] + self.buf[:size - first]
        self.pos = (self.pos + size) % len(self.buf)
        return data


def _produce(fd, ready, released, count, slots):
    # Only this parent process owns the anonymous descriptors and stdin pipe.
    args, kwargs, budget = pickle.load(sys.stdin.buffer)
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    import torch
    torch.set_num_threads(1)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs)
    size = os.fstat(fd).st_size
    with mmap.mmap(fd, size) as mapping:
        ring = Ring(mapping)
        free = size
        # Each ACK counts records. Retain sizes locally to release the exact
        # byte budget even when eventfd combines multiple consumer reads.
        pending = deque()
        low = low_watermark(slots)

        def reclaim():
            nonlocal free
            for _ in range(os.eventfd_read(released)):
                free += pending.popleft()
            budget.resize(size-free)

        pressure = False
        for i in range(count):
            if len(pending) >= slots:
                while len(pending) > low:
                    if 0 in select.select([released, 0], [], [])[0]:
                        return
                    reclaim()
            if i % 32 == 0:
                total, available = memory_limits()
                pressure = available < total // 5
            x, y, state, *docs = next(loader)
            # The CPU loader reuses its tensors. Freeze data AND pre-batch
            # replay state together before requesting the next batch.
            data = pickle.dumps((x.numpy(), y.numpy(), state, [d.numpy() for d in docs]), protocol=5)
            needed = ring.frame_size(len(data))
            if needed > size:
                raise MemoryError(f"Batch requires {needed} bytes, ring holds {size}")
            if needed > budget.rank_limit:
                raise MemoryError(f"Batch requires {needed} bytes, exceeds rank budget")
            direct = False
            while True:
                if select.select([released], [], [], 0)[0]:
                    reclaim()
                if free >= needed and not pressure and budget.resize(size-free+needed):
                    break
                if free == size:
                    # A paused outer queue may hold the whole budget. Hand one
                    # record straight to the reader, then wait for its ACK.
                    direct = True
                    output = sys.__stdout__.buffer
                    output.write(DIRECT + HEADER.pack(len(data)))
                    output.write(data)
                    output.flush()
                    if 0 in select.select([released, 0], [], [])[0]:
                        return
                    os.eventfd_read(released)
                    break
                readable, _, _ = select.select([released, 0], [], [], 0.05)
                if 0 in readable:
                    return
            if not direct:
                ring.put(data)
                free -= needed
                pending.append(needed)
                os.eventfd_write(ready, 1)
        # Keep the lease alive until the last buffered record has been copied out.
        while free < size:
            readable, _, _ = select.select([released, 0], [], [])
            if 0 in readable:
                return
            reclaim()


def prefetch(*args, batches, capacity, slots=DEFAULT_BATCHES, **kwargs):
    """Publish each batch only after the worker has finished writing it."""
    import torch
    low_watermark(slots)  # Reject unlimited depths before spawning a worker.
    device = torch.device(kwargs["device"])
    kwargs["device"] = "cpu"
    transfer = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    if capacity >= mmap.PAGESIZE:
        capacity -= capacity % mmap.PAGESIZE
    with ExitStack() as stack:
        def own(fd):
            stack.callback(os.close, fd)
            return fd

        from nanochat.prefetch_budget import Budget
        # The consumer owns the lease even if the producer is killed mid-batch.
        budget = stack.enter_context(Budget())
        fd = own(os.memfd_create("nanochat-batches"))
        os.ftruncate(fd, capacity)
        ring = Ring(stack.enter_context(mmap.mmap(fd, capacity)))
        ready = own(os.eventfd(0, os.EFD_SEMAPHORE))
        released = own(os.eventfd(0))
        cmd = [sys.executable, "-m", "nanochat.prefetch", *map(str, (fd, ready, released, batches, slots))]
        proc = subprocess.Popen(cmd, pass_fds=(fd, ready, released, budget.fd, budget.lock), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, start_new_session=True,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        try:
            pickle.dump((args, kwargs, budget), proc.stdin, protocol=5)
            proc.stdin.flush()
            for _ in range(batches):
                readable, _, _ = select.select([ready, proc.stdout], [], [])
                if ready in readable or select.select([ready], [], [], 0)[0]:
                    os.eventfd_read(ready)
                    data, _ = ring.pop()
                    os.eventfd_write(released, 1)
                else:
                    marker = proc.stdout.read(len(DIRECT))
                    if marker != DIRECT:
                        error = (marker + proc.stdout.read()).decode(errors="replace")
                        raise RuntimeError(f"Prefetch process stopped: {error}")
                    length, = HEADER.unpack(proc.stdout.read(HEADER.size))
                    data = proc.stdout.read(length)
                    if len(data) != length:
                        raise RuntimeError("Incomplete prefetch handoff")
                    os.eventfd_write(released, 1)
                x, y, state, docs = pickle.loads(data)
                x, y = torch.from_numpy(x), torch.from_numpy(y)
                docs = [torch.from_numpy(d) for d in docs]
                if transfer is not None:
                    # Fresh pinned staging storage remains alive through DMA via
                    # PyTorch's pinned allocator. No global synchronization.
                    consumer = torch.cuda.current_stream(device)
                    with torch.cuda.stream(transfer):
                        xy = torch.stack((x, y)).pin_memory().to(device, non_blocking=True)
                        docs = [d.pin_memory().to(device, non_blocking=True) for d in docs]
                    consumer.wait_stream(transfer)
                    for tensor in (xy, *docs):
                        tensor.record_stream(consumer)
                    x, y = xy.unbind()
                yield x, y, state, *docs
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stdin.close()


if __name__ == "__main__":
    try:
        with redirect_stdout(sys.stderr):
            _produce(*map(int, sys.argv[1:]))
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
