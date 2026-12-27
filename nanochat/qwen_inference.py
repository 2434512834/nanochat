"""Inference-only Qwen projections and fixed-capacity single-request CUDA decoding."""
import math
import torch
from torch import nn

from nanochat.fp8 import Float8Linear, _to_fp8
from nanochat.gpu_profiles.inference_graph import InferenceCUDAGraph


class PackedProjection(nn.Module):
    """Immutable projection for a dedicated inference model, never the training model."""

    @torch.no_grad()
    def __init__(self, layer, mode):
        super().__init__()
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.mode = mode
        w = layer.weight.detach()
        if mode == "fp8":
            packed, scale = _to_fp8(w, torch.float8_e4m3fn)
        else:
            limit = 127 if mode == "int8" else 448
            scale = w.float().abs().amax(1).clamp_min(1e-12) / limit
            normalized = (w.float() / scale[:, None]).clamp(-limit, limit)
            if mode == "int8":
                packed = normalized.round().to(torch.int8)
                scale = scale.bfloat16()
            else:
                packed = normalized.to(torch.float8_e4m3fn)
                self.register_buffer("one", scale.new_ones(()))
        self.register_buffer("weight", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach())

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Packed projections require eval() and disabled gradients")
        a = x.reshape(-1, self.in_features).contiguous()
        if self.mode == "int8":
            # The packed GEMV kernel is intended for decode. Prefill needs GEMM.
            if a.size(0) == 1:
                # Some CUDA builds return FP32 accumulators. Match the prefill
                # output dtype before adding bias and entering the residual path.
                y = torch.ops.aten._weight_int8pack_mm(a, self.weight, self.scale).to(a.dtype)
            else:
                weight = self.weight.to(a.dtype) * self.scale[:, None]
                y = torch.nn.functional.linear(a, weight)
        elif self.mode == "fp8":
            q, inv = _to_fp8(a, torch.float8_e4m3fn)
            y = torch._scaled_mm(q, self.weight.t(), scale_a=inv, scale_b=self.scale,
                                 out_dtype=a.dtype, use_fast_accum=True)
        else:
            # SM89 supports tensorwise scaling. Apply row and column scales after GEMM.
            inv = a.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 448
            q = (a.float()/inv).clamp(-448, 448).to(torch.float8_e4m3fn)
            raw = torch._scaled_mm(q, self.weight.t(), scale_a=self.one, scale_b=self.one,
                                   out_dtype=torch.float32, use_fast_accum=True)
            y = (raw * inv * self.scale).to(a.dtype)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.view(*x.shape[:-1], self.out_features)


def keep_bf16_projection(name, depth, policy):
    """Names are relative to model.model. Keep the two outer blocks at each end."""
    if policy == "none":
        return False
    if policy not in ("edges", "attention-edges") or depth <= 4:
        raise ValueError("Mixed precision requires edges or attention-edges and at least five blocks")
    parts = name.split(".")
    if len(parts) < 3 or parts[0] != "layers":
        return False
    index = int(parts[1])
    return index < 2 or index >= depth - 2 or (policy == "attention-edges" and parts[2] == "self_attn")


def _validate_prompt(ids, device):
    if (not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.size(0) != 1
            or ids.size(1) == 0 or ids.device != device or ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected one nonempty integer prompt [1, length] on the model device")


@torch.no_grad()
def _projection_inputs(model, ids):
    _validate_prompt(ids, model.device)
    if ids.size(1) > min(512, model.config.max_position_embeddings):
        raise ValueError("Calibration prompt exceeds 512 tokens or model context")
    inputs, handles = {}, []
    def capture(name):
        def hook(module, args):
            inputs[name] = args[0].detach()
        return hook
    try:
        for name, layer in model.model.named_modules():
            if isinstance(layer, nn.Linear):
                handles.append(layer.register_forward_pre_hook(capture(name)))
        model.model(ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return inputs


@torch.no_grad()
def prepare_inference(model, mode, *, cache=True, keep_bf16="none", calibration_ids=None,
                      max_error=0.10, report=None):
    """Pack only fresh Qwen models owned by the inference entry point."""
    if model.training or mode not in ("bf16", "int8", "fp8", "fp8-row", "nf4", "fp4"):
        raise ValueError("Expected eval model and a supported Qwen precision")
    if getattr(model, "peft_config", None) or getattr(model, "is_quantized", False):
        raise ValueError("Explicit projection conversion requires a full non-PEFT model")
    if mode != "bf16" and (model.device.type != "cuda" or model.dtype != torch.bfloat16):
        raise ValueError("Packed inference requires CUDA and BF16 base weights")
    if mode.startswith("fp8") and torch.cuda.get_device_capability(model.device) < (8, 9):
        raise ValueError("FP8 needs SM89 or newer")
    if mode == "int8" and not hasattr(torch.ops.aten, "_weight_int8pack_mm"):
        raise ValueError("The installed PyTorch has no INT8 weight-only kernel")
    if keep_bf16 != "none" and mode not in ("fp8-row", "nf4", "fp4"):
        raise ValueError("Mixed precision requires fp8-row, nf4 or fp4")
    if mode in ("nf4", "fp4"):
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ValueError("Qwen NF4/FP4 inference requires bitsandbytes") from exc
    auto = keep_bf16 == "auto"
    if auto and (not math.isfinite(max_error) or max_error < 0):
        raise ValueError("Expected a finite nonnegative projection error threshold")
    inputs = _projection_inputs(model, calibration_ids) if auto else {}
    replacements = {}
    for name, layer in list(model.model.named_modules()):
        if not isinstance(layer, nn.Linear):
            continue
        if mode == "bf16" or (not auto and keep_bf16 != "none" and
                              keep_bf16_projection(name, len(model.model.layers), keep_bf16)):
            if not isinstance(layer, Float8Linear):
                continue
            with torch.device("meta"):
                replacement = nn.Linear(layer.in_features, layer.out_features, bias=False)
            replacement.weight, replacement.bias = layer.weight, layer.bias
        elif mode in ("nf4", "fp4"):
            replacement = bnb.nn.Linear4bit(layer.in_features, layer.out_features,
                                            bias=layer.bias is not None, compute_dtype=torch.bfloat16,
                                            quant_type=mode)
            replacement.load_state_dict(layer.state_dict())
            replacement = replacement.to(layer.weight.device)
        elif mode == "fp8" and not cache:
            replacement = Float8Linear.from_float(layer)
        else:
            replacement = PackedProjection(layer, mode)
        replacement.eval()
        if auto:
            x = inputs[name]
            ref = torch.nn.functional.linear(x, layer.weight, layer.bias).float()
            error = ((replacement(x).float() - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            if not math.isfinite(error):
                raise FloatingPointError(f"Non-finite calibration error in {name}")
            if report is not None:
                report[name] = dict(error=error, bf16=error > max_error)
            if error > max_error:
                replacement = nn.Linear(layer.in_features, layer.out_features, bias=False, device="meta")
                replacement.weight, replacement.bias = layer.weight, layer.bias
            replacements[name] = replacement.eval()
        else:
            model.model.set_submodule(name, replacement)
    for name, layer in replacements.items():
        model.model.set_submodule(name, layer)
    return model


class GreedyGraph:
    """One fixed KV allocation per conversation. Reset before every prefill."""
    def __init__(self, model, capacity):
        from transformers import StaticCache
        if type(capacity) is not int or not 2 <= capacity <= model.config.max_position_embeddings:
            raise ValueError("Invalid CUDA graph capacity")
        if model.training or model.device.type != "cuda" or getattr(model.config, "sliding_window", None):
            raise ValueError("CUDA graph requires an eval CUDA model with full attention")
        self.model = model
        self.capacity = capacity
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.positions = torch.arange(capacity, device=model.device)
        self.pos = self.positions.new_zeros(1)
        self.token = self.positions.new_zeros((1, 1))
        self.graph = None

    def _step(self):
        visible = (self.positions <= self.pos).view(1, 1, 1, -1)
        return self.model(self.token, attention_mask=visible, past_key_values=self.cache,
                          cache_position=self.pos, position_ids=self.pos[None], use_cache=True,
                          logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)

    @torch.inference_mode()
    def generate(self, ids, count, eos):
        _validate_prompt(ids, self.model.device)
        length = ids.size(1)
        if type(count) is not int or length + count > self.capacity or count < 1:
            raise ValueError("Invalid CUDA graph prompt or generation budget")
        if self.graph is not None:
            self.cache.reset()
        out = self.model(ids, past_key_values=self.cache, cache_position=self.positions[:length],
                         use_cache=True, logits_to_keep=1)
        self.token.copy_(out.logits[:, -1].argmax(-1, keepdim=True))
        self.pos.fill_(length)
        if self.graph is None:
            stream = torch.cuda.Stream(device=ids.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = InferenceCUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.next_id = self._step()
        result = []
        stops = set(eos if isinstance(eos, (list,tuple)) else [eos])
        for i in range(count):
            current = self.token.item()
            result.append(current)
            if current in stops or i+1 == count:
                break
            self.graph.replay()
            self.token.copy_(self.next_id)
            self.pos.add_(1)
        return result
