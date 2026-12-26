import torch
from torch.utils.checkpoint import checkpoint


def recompute(module, *args, **kwargs):
    # Reading the CUDA generator state is forbidden during capture.
    capturing = (not torch.compiler.is_compiling() and isinstance(args[0], torch.Tensor)
                 and args[0].is_cuda and torch.cuda.is_current_stream_capturing())
    if capturing and getattr(getattr(module, "attn", None), "attention_dropout", 0.0):
        raise ValueError("CUDA graph block recomputation cannot replay attention dropout. Use --recompute=mlp or off.")
    return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=not capturing, **kwargs)


def memory_options(parser):
    parser.add_argument("--recompute", choices=("off", "block", "alternate", "mlp"), default="off")
    parser.add_argument("--loss-chunk-size", type=int, default=0,
                        help="Limit CE, preference or RLVR projections to this many rows and recompute on "
                             "backward (selects supervised rows in preference and RLVR scoring, 0 disables)")


def effective_projection_chunk(size, saved_settings, key):
    """Require the saved projection size to match the requested resume configuration."""
    if type(size) is not int or size < 0:
        raise ValueError("Projection chunk size must be a nonnegative integer")
    if saved_settings is None:
        return size
    saved = saved_settings.get(key, 0)
    if type(saved) is not int or saved != size:
        raise ValueError(f"Resume contract differs for {key}")
    return size


def configure_memory(model, args):
    if args.loss_chunk_size < 0:
        raise ValueError("Negative loss chunk size")
    model.loss_chunk_size = args.loss_chunk_size
    if getattr(args, "response_active_only", False):
        # SFT resolves its sparse projection size against the resume configuration.
        model.sparse_loss_chunk_size = args.loss_chunk_size
    model.recompute_mode = args.recompute
    if args.recompute != "off" or hasattr(model, "transformer"):
        for block in model.transformer.h:
            block.recompute_mlp = args.recompute == "mlp"
