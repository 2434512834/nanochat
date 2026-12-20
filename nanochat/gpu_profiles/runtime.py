"""Assemble the selected training policy without adding model parameters."""
import torch

from . import execution, loss, moe, policy


def configure(model, args, device, distributed, profile):
    args, switches = policy.resolve(args, profile, model.config.experts, mx_qat=model.config.mx_qat)
    local_attention = bool(profile and profile.name == "4060" and device.type == "cuda"
                           and model.compute_dtype == torch.bfloat16 and not args.fp8
                           and not distributed and not getattr(args, "independent_documents", True))
    for block in model.transformer.h:
        block.attn.local_4060_kernels = local_attention
    report = dict(profile=profile.name if profile else "generic", switches=switches,
                  family=profile.family if profile else None,
                  purpose=profile.purpose if profile else None,
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
                  attention=model.attention_backend, dtype=str(model.compute_dtype),
                  microbatch=args.device_batch_size, fp8=args.fp8,
                  recompute=args.recompute, loss_chunk_size=model.loss_chunk_size)
    report["local_4060_kernels"] = local_attention
    report["fused_ce"] = loss.configure(model, args, device)
    report.update(moe.configure(model, args, profile, device, distributed))
    report.update(execution.configure(model, args, device, distributed))
    return report
