"""Canonical training model modes and compatibility with saved Graph switches."""

import sys


MODES = ("auto", "eager", "compile", "cuda-graph", "compile-cuda-graph", "graph", "compile-graph", "inductor-graph")
EXPLICIT_GRAPH = ("graph", "compile-graph")
COMPILE_OPTIONS = {"triton.cudagraphs": False}


def add_execution_mode(parser):
    parser.add_argument("--execution-mode", choices=MODES,
                        help="Training model execution strategy (default: existing stage policy)")


def _supplied(flag, argv):
    return any(arg.split("=", 1)[0] == flag for arg in argv)


def resolve_execution_args(args, *, base=False, saved=None, argv=None):
    """Restore the original request, then translate explicit modes into existing gates."""
    def canonical(request):
        if request == "cuda-graph":
            return "graph" if base else "inductor-graph"
        if request == "compile-cuda-graph":
            return "compile-graph" if base else "inductor-graph"
        return request

    mode = canonical(getattr(args, "execution_mode", None))
    argv = sys.argv[1:] if argv is None else argv
    legacy_options = [name for name in ("cuda_graph", "compile_graph_model")
                      if _supplied("--" + name.replace("_", "-"), argv)]
    if mode is not None and legacy_options:
        raise ValueError("--execution-mode conflicts with --cuda-graph and --compile-graph-model")
    if saved is not None:
        previous = canonical(saved.get("execution_mode"))
        if mode is not None and mode != previous:
            raise ValueError("--execution-mode differs from the checkpoint training request")
        if previous is not None and any(getattr(args, name) != saved.get(name) for name in legacy_options):
            raise ValueError("Legacy Graph flags cannot override the checkpoint execution mode")
        if previous is None and "cuda_graph" in saved:
            if _supplied("--cuda-graph", argv) and args.cuda_graph != saved["cuda_graph"]:
                raise ValueError("--cuda-graph differs from the checkpoint training request")
            args.cuda_graph = saved["cuda_graph"]
        args.execution_mode = mode = previous
    if mode is not None and mode not in MODES:
        raise ValueError(f"Invalid checkpoint execution mode {mode!r}")
    if base and mode == "inductor-graph":
        raise ValueError("BASE supports explicit Graph capture instead of Inductor Graph")
    if not base and mode in EXPLICIT_GRAPH:
        raise ValueError(f"{mode} requires the BASE explicit Graph executor")
    args.execution_mode = mode
    args._graph_required = (mode in (*EXPLICIT_GRAPH, "inductor-graph")
                            or (_supplied("--cuda-graph", argv) and args.cuda_graph == "on"))
    if mode in (None, "auto"):
        return
    args.cuda_graph = "on" if mode in (*EXPLICIT_GRAPH, "inductor-graph") else "off"
    if base:
        args.compile_graph_model = mode == "compile-graph"
        if mode in ("eager", "compile") and any(
                getattr(args, key, None) == "on" for key in ("compile_projection", "compile_rmsnorm")):
            raise ValueError("Explicit eager/compile mode conflicts with local projection or RMSNorm compilation")


def keep_plan_execution(args, *, legacy_default=True):
    """Keep historical plan defaults unless the stage supplies a canonical request."""
    names = {arg.split("=", 1)[0] for arg in args}
    if "--execution-mode" in names:
        if names & {"--cuda-graph", "--compile-graph-model"}:
            raise ValueError("A stage plan cannot mix canonical execution mode with legacy Graph flags")
    elif legacy_default and "--cuda-graph" not in names:
        args.append("--cuda-graph=off")


def model_execution(mode, *, saved=None):
    """Freeze the resolved training region without saving device state or compiler caches."""
    record = {"version": 1, "mode": mode, "region": "model_forward"}
    previous = (saved or {}).get("model_execution")
    if previous is not None and (previous != record or type(previous.get("version")) is not int):
        raise ValueError("Resolved model execution differs from the checkpoint training region")
    return record
