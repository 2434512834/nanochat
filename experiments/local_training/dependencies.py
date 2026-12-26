"""Local distribution inventory. Hash installed manifests, not hypothetical wheels."""
import hashlib
import json
import platform
import subprocess
from importlib import metadata

PACKAGES = ("torch triton flash-attn fla-core flash-linear-attention cut-cross-entropy liger-kernel "
            "numpy psutil pyarrow rustbpe tiktoken pytest kernels wandb filelock jsonschema openpyxl "
            "ijson xlrd xlwt pillow pyyaml nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 "
            "nvidia-nccl-cu12").split()


def inventory():
    import torch
    records = {}
    for name in PACKAGES:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            records[name] = {"status": "not installed"}
            continue
        record = {"version": dist.version}
        for file in dist.files or ():
            if file.name in ("METADATA", "RECORD") and file.parent.name.endswith(".dist-info"):
                record[file.name + "_sha256"] = hashlib.sha256(dist.locate_file(file).read_bytes()).hexdigest()
        records[name] = record
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    return dict(python=platform.python_version(), platform=platform.platform(), driver=driver,
                gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                cuda=torch.version.cuda, dependencies=records)


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
