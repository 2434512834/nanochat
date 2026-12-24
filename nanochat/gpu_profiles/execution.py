from .graph import graph_blocker


def configure(model, args, device, distributed, *, reason=None):
    if reason is None:
        reason = graph_blocker(model, args, device, distributed)
    if reason and (args.cuda_graph == "on" or args.fa2_mode == "merged-graph"):
        raise ValueError(f"Cannot capture CUDA graph: {reason}")
    local = reason is None
    report = {"graph": reason is None, "graph_blocker": reason}
    for name in ("projection", "rmsnorm"):
        mode = getattr(args, "compile_" + name)
        if mode == "on" and not local:
            raise ValueError(f"--compile-{name}=on requires the single GPU graph path")
        report["compile_" + name] = mode == "on"
    model.require_graph = args.cuda_graph == "on"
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
