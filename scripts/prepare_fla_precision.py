"""Create a private fla-core 0.6.2 import overlay with FP32 BF16-SiLU backward preactivations.

Run with the training interpreter, then prepend the printed directory to PYTHONPATH.
"""
import argparse
import hashlib
import shutil
import subprocess
import tempfile
from importlib import metadata, util
from pathlib import Path


def prepare(destination, *, kda_fp32=False):
    source = Path(util.find_spec("fla").origin).resolve().parent
    relative = Path("modules/causal_conv1d/ops.py")
    distribution = metadata.distribution("fla-core")
    if distribution.version != "0.6.2" or hashlib.sha256((source / relative).read_bytes()).hexdigest() != (
        "ee7e7b8d07d5ce33c6e739ef10b87651344ea9e09615e5dc23f1978c1a5e9869"
    ):
        raise ValueError("Expected the audited, unmodified fla-core 0.6.2 convolution source")
    destination = destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new overlay directory outside the source package")
    destination.parent.mkdir(parents=True, exist_ok=True)
    patch_dir = Path(__file__).resolve().parents[1] / "patches/fla-core-0.6.2"
    patches = [patch_dir / "silu-preactivation.patch"]
    if kda_fp32:
        chunk = source / "ops/kda/chunk.py"
        if hashlib.sha256(chunk.read_bytes()).hexdigest() != (
            "2e815483ada52e3b54cf0fca0ba314697859021f80b1bde298a5723e3a453608"
        ):
            raise ValueError("Expected the audited, unmodified fla-core 0.6.2 KDA source")
        patches.append(patch_dir / "kda-fp32.patch")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        overlay = Path(tmp) / "overlay"
        shutil.copytree(source, overlay / "fla", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Preserve importlib.metadata.version("fla-core") for standalone target installs.
        info = next(f for f in distribution.files if f.name == "METADATA" and f.parent.suffix == ".dist-info")
        shutil.copytree(Path(distribution.locate_file(info)).parent, overlay / info.parent)
        for patch in patches:
            subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)], cwd=overlay,
                           check=True, stdout=subprocess.PIPE)
        overlay.rename(destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--kda-fp32", action="store_true",
                        help="Use FP32 internal KDA operands for CUDA BF16. Launch training with "
                             "TRITON_F32_DEFAULT=ieee and FLA_TRIL_PRECISION=ieee.")
    args = parser.parse_args()
    prepare(args.destination, kda_fp32=args.kda_fp32)
