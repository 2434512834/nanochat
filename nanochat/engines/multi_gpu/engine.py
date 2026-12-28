"""torchrun/NCCL initialization for each local rank."""

class MultiGPUEngine:
    def __init__(self, launch, device_type, *, cpu_distributed=False):
        self.launch = launch
        self.device_type = device_type
        self.cpu_distributed = cpu_distributed

    def initialize(self):
        import torch
        import torch.distributed as dist
        from nanochat.engines.runtime_shared import prepare_compute

        prepare_compute(self.device_type)
        if self.device_type == "cuda":
            device = torch.device("cuda", self.launch.local_rank)
            torch.cuda.set_device(device)
            dist.init_process_group(backend="nccl", device_id=device)
            dist.barrier()
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend="gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != self.launch.world_size or rank != self.launch.rank:
            dist.destroy_process_group()
            raise RuntimeError("distributed runtime does not match the validated torchrun launch")
        if self.device_type == "cuda" and (device.type != "cuda" or device.index != self.launch.local_rank):
            raise RuntimeError("distributed process is not bound to LOCAL_RANK")
        return True, rank, self.launch.local_rank, world, device

    def cleanup(self):
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
