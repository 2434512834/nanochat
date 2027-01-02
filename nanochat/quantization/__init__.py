"""Explicit native text quantization contracts."""

from dataclasses import dataclass, asdict, field
import torch
import yaml

from nanochat.config_catalog import read_yaml_profile

FORMATS = {"int4": 4, "int8": 8, "nf4": 4, "mx_fp4": 4, "e4m3": 8, "e5m2": 8}
REGISTRY = dict(
    method=("none", "rtn", "gptq", "awq", "smoothquant", "qat"),
    weight_dtype=tuple(FORMATS),
    activation_dtype=("none", "int8", "mx_fp8"),
    kv_cache_dtype=("none", "int8", "int4", "e4m3", "e5m2"),
    compute_dtype=("float32", "bfloat16"),
    scale_dtype=("float32",),
    accumulator_dtype=("float32",),
    granularity=("tensor", "channel", "group", "block"),
    rounding_mode=("nearest_even",),
    calibration_method=("minmax", "percentile", "mse"),
    backend=("auto", "reference", "tiled", "native", "fused"),
)


@dataclass(frozen=True)
class QuantizationConfig:
    enabled: bool = False
    method: str = "none"
    weight_dtype: str = "int8"
    activation_dtype: str = "none"
    kv_cache_dtype: str = "none"
    compute_dtype: str = "float32"
    accumulator_dtype: str = "float32"
    scale_dtype: str = "float32"
    group_size: int = 32
    block_size: int = 32
    granularity: str = "group"
    symmetric: bool = True
    zero_point: bool = False
    rounding_mode: str = "nearest_even"
    calibration_method: str = "minmax"
    calibration_samples: int = 8
    seed: int = 42
    target_modules: tuple = ("transformer.h.*.attn.c_*", "transformer.h.*.mlp.c_*")
    excluded_modules: tuple = ()
    overrides: dict = field(default_factory=dict)
    backend: str = "reference"
    allow_fallback: bool = False
    qat_enabled: bool = False
    quantization_version: int = 1
    alpha: float = 0.5
    damping: float = 0.01
    max_hessian_width: int = 2048
    observe_from: int = 1
    fake_from: int = 1
    freeze_from: int = 0
    ema: float = 0.9

    def __post_init__(self):
        for k, choices in REGISTRY.items():
            if getattr(self, k) not in choices:
                raise ValueError(k)
        for k in (
            "enabled",
            "symmetric",
            "zero_point",
            "allow_fallback",
            "qat_enabled",
        ):
            if type(getattr(self, k)) is not bool:
                raise ValueError(k)
        for k in ("target_modules", "excluded_modules"):
            v = getattr(self, k)
            if not isinstance(v, (tuple, list)) or not all(
                isinstance(x, str) and x for x in v
            ):
                raise ValueError(k)
            object.__setattr__(self, k, tuple(v))
        for k in (
            "group_size",
            "block_size",
            "calibration_samples",
            "max_hessian_width",
            "observe_from",
            "fake_from",
            "quantization_version",
        ):
            if type(getattr(self, k)) is not int or getattr(self, k) < 1:
                raise ValueError(k)
        if (
            not self.target_modules
            or not isinstance(self.overrides, dict)
            or not all(
                isinstance(k, str) and k and v in FORMATS
                for k, v in self.overrides.items()
            )
            or self.enabled != (self.method != "none")
            or self.qat_enabled != (self.method == "qat")
            or self.symmetric == self.zero_point
            or self.group_size not in (32, 64, 128, 256)
            or self.block_size != 32
            or self.quantization_version != 1
            or type(self.seed) is not int
            or type(self.freeze_from) is not int
            or self.fake_from < self.observe_from
            or (self.freeze_from and self.freeze_from <= self.fake_from)
            or not 0 <= self.alpha <= 1
            or not 0 < self.damping <= 1
            or not 0 <= self.ema < 1
        ):
            raise ValueError("Invalid policy, scale or schedule")
        if not self.enabled and (
            self.activation_dtype != "none"
            or self.kv_cache_dtype != "none"
            or self.overrides
        ):
            raise ValueError("Quantization disabled")
        if self.weight_dtype not in ("int4", "int8") and not self.symmetric:
            raise ValueError("Affine integers only")
        if self.weight_dtype == "mx_fp4" and (
            self.granularity != "block" or self.calibration_method != "minmax"
        ):
            raise ValueError("MX requires 32-wide E8M0 blocks")
        if self.qat_enabled and self.activation_dtype == "mx_fp8":
            raise ValueError("MXFP8 activation simulation is inference-only")
        if self.activation_dtype == "mx_fp8" and self.weight_dtype != "mx_fp4":
            raise ValueError("MX weights required")
        if self.method == "gptq" and (
            not self.symmetric
            or self.granularity != "group"
            or self.weight_dtype not in ("int4", "int8")
            or self.calibration_method != "minmax"
        ):
            raise ValueError("Grouped GPTQ only")
        if self.method == "smoothquant" and (
            self.weight_dtype,
            self.activation_dtype,
        ) != ("int8", "int8"):
            raise ValueError("W8A8 required")
        if self.qat_enabled and (
            self.backend != "reference"
            or self.weight_dtype not in ("int8", "int4", "e4m3")
            or self.kv_cache_dtype != "none"
            or self.overrides
            or self.calibration_method != "minmax"
        ):
            raise ValueError("Unsupported QAT combination")

        if (
            self.qat_enabled
            and self.weight_dtype == "e4m3"
            and (
                self.compute_dtype != "bfloat16"
                or self.granularity != "tensor"
                or self.activation_dtype != "none"
                or self.fake_from != 1
                or self.freeze_from
            )
        ):
            raise ValueError("FP8 uses native tensorwise BF16 training")

    @classmethod
    def read(cls, path):
        class UniqueLoader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                mapping = super().construct_mapping(node, deep)
                if len(mapping) != len(node.value):
                    raise ValueError("Duplicate quantization field")
                return mapping

        data = read_yaml_profile(path, "quantization", loader=UniqueLoader)
        if not isinstance(data, dict) or data.keys() - cls.__dataclass_fields__.keys():
            raise ValueError("Unknown quantization fields")
        return cls(**data)

    def document(self):
        return asdict(self)


def capabilities(device):
    import importlib.util
    from importlib.metadata import version

    dev = torch.device(device)
    cuda = dev.type == "cuda"
    deps = {
        k: version(k) if importlib.util.find_spec(k) else None
        for k in ("triton", "torchao", "safetensors")
    }
    results = {}
    for kind in ("int8", "e4m3", "e5m2"):
        try:
            x = torch.ones(32, 32, device=dev)
            if kind == "int8":
                y = torch._int_mm(x.to(torch.int8), x.to(torch.int8))
            else:
                dtype = torch.float8_e4m3fn if kind == "e4m3" else torch.float8_e5m2
                s = torch.ones((), device=dev)
                y = torch._scaled_mm(
                    x.to(dtype),
                    x.to(dtype).T,
                    scale_a=s,
                    scale_b=s,
                    out_dtype=torch.bfloat16,
                )
            results[kind] = bool((y == 32).all())
        except (RuntimeError, AttributeError, TypeError) as exc:
            results[kind] = str(exc).splitlines()[0][:200]
    return dict(
        alignment={
            "native_int8": "pad M,N,K to 32; K<=131071",
            "fused_int4": "positive group multiple of 32, masked tails",
            "fp8_probe": "32x32, RHS column major",
        },
        device=str(dev),
        gpu=torch.cuda.get_device_name(dev) if cuda else None,
        capability=torch.cuda.get_device_capability(dev) if cuda else None,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        dependencies=deps,
        gemm_32x32=results,
        registry=REGISTRY,
    )
