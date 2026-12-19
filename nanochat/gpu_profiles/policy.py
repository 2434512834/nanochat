"""Resolve once before training. No runtime fallback for required features."""
from argparse import Namespace
from dataclasses import fields

from .schema import Optimizations


def resolve(args, profile, experts):
    switches = {}
    for item in fields(Optimizations):
        name = item.name
        value = getattr(args, name, None)
        if value is None:
            active = profile is not None and getattr(profile.optimizations, name)
            if not experts and name in ("grouped_gemm", "moe_fusion", "tune_gemm"):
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
