"""Single-device initialization without a distributed process group."""

class SingleGPUEngine:
    def __init__(self, launch, device_type):
        self.launch = launch
        self.device_type = device_type

    def initialize(self):
        import torch
        from nanochat.engines.runtime_shared import prepare_compute

        prepare_compute(self.device_type)
        if self.device_type == "cuda":
            device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(device)
        else:
            device = torch.device(self.device_type)
        return False, 0, 0, 1, device

    def cleanup(self):
        pass
