"""Assemble the selected training policy without adding model parameters."""
import torch

from . import execution, loss, moe, policy


def configure(model, args, device, distributed, profile, *, remaining_microsteps=None,
              isolated_length_warmup=False):
    requested_ce = getattr(args, "fused_ce", None)
    requested = args
    args, switches = policy.resolve(args, profile, model.config.experts, mx_qat=model.config.mx_qat)
    moe_fallbacks = {}
    if any(switches[key] == "on" for key in ("grouped_gemm", "moe_fusion", "tune_gemm")):
        reasons = moe.capability_reasons(model, args, profile, device, distributed)
        for key, reason in reasons.items():
            if switches[key] != "on" or reason is None:
                continue
            if getattr(requested, key, None) == "on":
                raise ValueError(f"--{key.replace('_', '-')}=on unavailable: {reason}")
            switches[key] = "off"
            setattr(args, key, "off")
            moe_fallbacks[key] = reason
    if model.config.text_profile == "qwen4" and args.fused_ce == "on":
        if requested_ce == "on":
            raise ValueError("--fused-ce=on applies a logit softcap incompatible with qwen4")
        args.fused_ce = switches["fused_ce"] = "off"
    local_attention = bool(profile and profile.name == "4060" and device.type == "cuda"
                           and model.compute_dtype == torch.bfloat16 and not args.fp8
                           and not distributed and not getattr(args, "independent_documents", False))
    for block in model.transformer.h:
        block.attn.local_4060_kernels = local_attention
    report = dict(profile=profile.name if profile else "generic", switches=switches,
                  family=profile.family if profile else None,
                  purpose=profile.purpose if profile else None,
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
                  attention=model.attention_backend, dtype=str(model.compute_dtype),
                  attention_backend_evidence="configured_path",
                  microbatch=args.device_batch_size, fp8=args.fp8,
                  recompute=args.recompute, loss_chunk_size=model.loss_chunk_size)
    report["moe_fallbacks"] = moe_fallbacks
    report["local_4060_kernels"] = local_attention
    report["fused_ce"] = loss.configure(model, args, device, required=requested_ce == "on")
    if not report["fused_ce"]:
        switches["fused_ce"] = "off"
    report.update(moe.configure(model, args, profile, device, distributed,
                                required_tune=getattr(requested, "tune_gemm", None) == "on"))
    if "tune_unavailable" in report:
        switches["tune_gemm"] = "off"
        moe_fallbacks["tune_gemm"] = report["tune_unavailable"]
    reason = execution.graph_blocker(model, args, device, distributed)
    if reason is None and remaining_microsteps is not None and 0 < remaining_microsteps <= 3:
        # Only dense, fixed-shape resumes can prime capture without mutating
        # routing statistics or changing the active sequence length.
        if (getattr(requested, "resume_from_step", -1) <= 0 or model.config.experts
                or (getattr(requested, "length_warmup", None) and not isolated_length_warmup)
                or model.config.mx_qat):
            reason = "needs at least 4 microsteps (3 warmups and 1 replay)"
            if getattr(requested, "resume_from_step", -1) > 0 and getattr(requested, "length_warmup", None):
                reason += " for strict resume with length warmup"
    if reason:
        # A profile is advisory. Preserve explicit requests so conflicts fail closed.
        for key in ("cuda_graph", "compile_projection", "compile_rmsnorm"):
            if getattr(requested, key, None) is None:
                switches[key] = "off"
                setattr(args, key, "off")
    report.update(execution.configure(model, args, device, distributed, reason=reason))
    return report
