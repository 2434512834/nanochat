import torch
from torch.utils.checkpoint import checkpoint


def recompute(module, *args):
    # Reading the CUDA generator state is forbidden during capture.
    capturing = (not torch.compiler.is_compiling() and isinstance(args[0], torch.Tensor)
                 and args[0].is_cuda and torch.cuda.is_current_stream_capturing())
    if capturing and getattr(getattr(module, "attn", None), "attention_dropout", 0.0):
        raise ValueError("CUDA graph block recomputation cannot replay attention dropout. Use --recompute=mlp or off.")
    return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=not capturing)


def memory_options(parser):
    parser.add_argument("--recompute", choices=("off", "block", "alternate", "mlp"), default="off")
    parser.add_argument("--loss-chunk-size", type=int, default=0)


def configure_memory(model, args):
    if args.loss_chunk_size < 0:
        raise ValueError("Negative loss chunk size")
    model.loss_chunk_size = args.loss_chunk_size
    model.recompute_mode = args.recompute
    if args.recompute != "off" or hasattr(model, "transformer"):
        for block in model.transformer.h:
            block.recompute_mlp = args.recompute == "mlp"
