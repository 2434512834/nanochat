"""Linux/WSL CPU topology and effective resource limits, independent of CUDA."""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import platform


def _text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def parse_cpu_list(value):
    cpus = set()
    for entry in value.split(",") if value else ():
        first, separator, last = entry.partition("-")
        start, stop = int(first), int(last if separator else first)
        if start < 0 or stop < start:
            raise ValueError(f"Invalid CPU list {value!r}")
        cpus.update(range(start, stop + 1))
    return tuple(sorted(cpus))


def _cgroup_dirs(root, membership):
    # If the cgroup namespace remapped its root, the files may already be at root.
    group = next((line.split(":", 2)[2] for line in membership.splitlines() if line.startswith("0::")), "/")
    root = Path(root).resolve()
    leaf = (root / group.lstrip("/")).resolve()
    if not leaf.is_relative_to(root) or not leaf.is_dir():
        leaf = root
    return (leaf, *(parent for parent in leaf.parents if parent.is_relative_to(root)))


def _bounded_limits(directories):
    quota, headroom, memory = [], [], []
    for directory in directories:
        maximum = _text(directory / "cpu.max").split()
        if len(maximum) == 2 and maximum[0].isdigit() and int(maximum[1]) > 0:
            quota.append(int(maximum[0]) / int(maximum[1]))
        limit = _text(directory / "memory.max")
        if limit.isdigit():
            memory.append(int(limit))
            usage = _text(directory / "memory.current")
            if usage.isdigit():
                headroom.append(max(0, int(limit) - int(usage)))
    return min(quota, default=None), min(memory, default=None), min(headroom, default=None)


def _cpu_identity(cpuinfo, affinity):
    records = []
    for block in cpuinfo.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                fields[key.strip()] = value.strip()
        if not fields.get("processor", "").isdigit() or int(fields["processor"]) in affinity:
            records.append(fields)
    flags = [set((record.get("flags") or record.get("Features") or "").split())
             for record in records if "flags" in record or "Features" in record]
    info = next((record for record in records if record), {})
    return info, set.intersection(*flags) if flags else set()


@dataclass(frozen=True)
class Host:
    architecture: str
    vendor: str
    model: str
    features: tuple[str, ...]
    affinity: tuple[int, ...]
    cores: tuple[tuple[int, ...], ...]
    numa_nodes: tuple[tuple[int, tuple[int, ...]], ...]
    quota_cores: float | None
    cpuset: tuple[int, ...]
    memory_limit_bytes: int | None
    available_bytes: int | None

    @property
    def native_bf16(self):
        features = set(self.features)
        return ({"amx_tile", "amx_bf16"} <= features or {"avx512f", "avx512_bf16"} <= features
                or (self.architecture in ("aarch64", "arm64") and bool({"bf16", "svebf16"} & features)))

    @property
    def thread_budget(self):
        return min(len(self.affinity), max(1, int(self.quota_cores))) if self.quota_cores is not None else len(self.affinity)

    @property
    def spread(self):
        # Use one hardware thread per physical core before using SMT siblings.
        return tuple(cpu for i in range(max(map(len, self.cores))) for core in self.cores for cpu in core[i:i+1])

    def as_dict(self):
        return {**asdict(self), "native_bf16_candidate": self.native_bf16, "thread_budget": self.thread_budget,
                "physical_cores": len(self.cores), "logical_cores": len(self.affinity)}


def detect(*, proc=Path("/proc"), sys=Path("/sys"), cgroup=Path("/sys/fs/cgroup"), affinity=None):
    if affinity is None:
        affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)
    affinity = set(affinity)
    dirs = _cgroup_dirs(cgroup, _text(proc / "self/cgroup"))
    cpuset = next((parse_cpu_list(value) for group in dirs
                   if (value := _text(group / "cpuset.cpus.effective"))), ())
    if cpuset:
        affinity.intersection_update(cpuset)
    if not affinity:
        raise ValueError("CPU affinity and cgroup cpuset have no common CPU")
    info, flags = _cpu_identity(_text(proc / "cpuinfo"), affinity)
    features = sorted(flags & {"amx_bf16", "amx_tile", "avx512_bf16", "avx512f", "avx2", "bf16", "svebf16", "sve", "asimd"})
    cpuroot = sys / "devices/system/cpu"
    cores = {
        tuple(sorted(set(parse_cpu_list(_text(cpuroot / f"cpu{cpu}/topology/thread_siblings_list"))) & affinity))
        for cpu in affinity
    } - {()}
    identified = set().union(*cores)
    cores.update((cpu,) for cpu in affinity - identified)
    nodes = []
    for directory in (sys / "devices/system/node").glob("node[0-9]*"):
        cpus = tuple(sorted(set(parse_cpu_list(_text(directory / "cpulist"))) & affinity))
        if cpus:
            nodes.append((int(directory.name[4:]), cpus))
    quota, memory, headroom = _bounded_limits(dirs)
    system_available = next((int(line.split()[1]) * 1024 for line in _text(proc / "meminfo").splitlines()
                             if line.startswith("MemAvailable:")), None)
    available = min((v for v in (system_available, headroom) if v is not None), default=None)
    return Host(platform.machine(), info.get("vendor_id") or info.get("CPU implementer") or "unknown",
                info.get("model name") or info.get("Hardware") or platform.processor() or "unknown", tuple(features),
                tuple(sorted(affinity)), tuple(sorted(cores)), tuple(sorted(nodes)), quota, cpuset, memory, available)


def peak_rss_bytes():
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if platform.system() == "Darwin" else value * 1024
