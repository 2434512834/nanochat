"""Device-independent setup shared by both training runtimes."""


def prepare_compute(device_type):
    import torch

    if device_type not in ("cuda", "cpu", "mps"):
        raise ValueError("device type must be cuda, cpu or mps")
    if device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")
    if device_type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS training requested but MPS is unavailable")
    torch.manual_seed(42)
    if device_type == "cuda":
        torch.cuda.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
