"""CUDA graphs whose generator bookkeeping can be shared with later training captures."""
import torch


class InferenceCUDAGraph(torch.cuda.CUDAGraph):
    def capture_begin(self, *args, **kwargs):
        # PyTorch can retain these tensors after this inference graph's capture.
        # Only the metadata allocation needs normal, mutable tensors.
        with torch.inference_mode(False), torch.no_grad():
            return super().capture_begin(*args, **kwargs)
