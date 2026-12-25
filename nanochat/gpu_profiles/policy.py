"""Resolve once before training. No runtime fallback for required features."""
from argparse import Namespace
from dataclasses import fields

from .schema import Optimizations


def restore_switches(args, saved, supplied):
    """Restore resolved BASE choices, including prior implicit GPU defaults."""
    switches = saved.get("gpu_optimization", {}).get("switches", {})
    for field in fields(Optimizations):
        key = field.name
        if key not in switches:
            continue
        value = switches[key]
        if value not in ("on", "off"):
            raise ValueError(f"Invalid saved GPU switch {key}")
        requested = getattr(args, key, None)
        if requested is not None and requested != value:
            raise ValueError(f"--{key.replace('_', '-')} conflicts with the resumed GPU policy")
        setattr(args, key, value)
    if "compile_graph_model" in saved:
        frozen = saved["compile_graph_model"]
        if type(frozen) is not bool or (supplied("compile_graph_model") and args.compile_graph_model != frozen):
            raise ValueError("--compile-graph-model conflicts with the resumed GPU policy")
        args.compile_graph_model = frozen


def resolve(args, profile, experts, *, mx_qat=False):
    switches = {}
    eager_only = {"cuda_graph", "compile_projection", "compile_rmsnorm", "grouped_gemm", "moe_fusion", "tune_gemm"}
    for item in fields(Optimizations):
        name = item.name
        value = getattr(args, name, None)
        if mx_qat and name in eager_only:
            if value == "on":
                raise ValueError(f"--{name.replace('_', '-')}=on is incompatible with reference MX-QAT")
            value = "off"
        if value is None:
            active = profile is not None and getattr(profile.optimizations, name)
            if not experts and name in ("grouped_gemm", "moe_fusion", "tune_gemm"):
                active = False
            if name in ("moe_fusion", "tune_gemm") and getattr(args, "grouped_gemm", None) == "off":
                active = False
            value = "on" if active else "off"
        if value not in ("on", "off"):
            raise ValueError(f"--{name.replace('_', '-')} requires on or off")
        switches[name] = value
    if switches["grouped_gemm"] == "off":
        for key in ("moe_fusion", "tune_gemm"):
            if switches[key] == "on":
                raise ValueError(f"--{key.replace('_', '-')}=on requires --grouped-gemm=on")
    return Namespace(**{**vars(args), **switches}), switches
