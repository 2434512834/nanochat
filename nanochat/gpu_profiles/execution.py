from .graph import graph_blocker


def configure(model, args, device, distributed, *, reason=None, required=None):
    if getattr(args, "compile_graph_model", False) and (
            args.compile_projection == "on" or args.compile_rmsnorm == "on"):
        raise ValueError("Full model compile cannot be combined with local projection/rmsnorm compile")
    if reason is None:
        reason = graph_blocker(model, args, device, distributed)
    if required is None:
        required = args.cuda_graph == "on"
    if reason and required:
        raise ValueError(f"Cannot capture CUDA graph: {reason}")
    local = reason is None
    report = {"graph": reason is None, "graph_required": required, "graph_blocker": reason}
    for name in ("projection", "rmsnorm"):
        mode = getattr(args, "compile_" + name)
        if mode == "on" and not local:
            raise ValueError(f"--compile-{name}=on requires the single GPU graph path")
        report["compile_" + name] = mode == "on"
    model.require_graph = required
    for block in model.transformer.h:
        if hasattr(block.attn, "compiled_projection"):
            del block.attn.compiled_projection
    for module in (model, *model.transformer.h):
        if hasattr(module, "compiled_norm"):
            del module.compiled_norm
    if report["compile_projection"]:
        from .projection import install
        install(model)
    if report["compile_rmsnorm"]:
        from .rmsnorm import install
        install(model)
    return report
