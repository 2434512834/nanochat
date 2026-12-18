from torch.utils.checkpoint import checkpoint


def recompute(module, *args):
    return checkpoint(module, *args, use_reentrant=False)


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
