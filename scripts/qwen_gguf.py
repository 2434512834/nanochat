"""Export a local HF Qwen directory to GGUF using a local llama.cpp build."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--llama-src", required=True, type=Path)
    p.add_argument("--bin", required=True, type=Path)
    p.add_argument("--formats", nargs="+", choices=["Q4_K_M","Q8_0"], default=["Q4_K_M","Q8_0"])
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if not (args.source/"config.json").is_file():
        p.error("Expected a full Hugging Face model directory")
    with tempfile.TemporaryDirectory(dir=args.output) as folder:
        base = Path(folder)/"base.gguf"
        subprocess.run([sys.executable, args.llama_src/"convert_hf_to_gguf.py", args.source,
                        "--outfile", base, "--outtype", "bf16"], check=True)
        for fmt in args.formats:
            dest = args.output/f"{fmt}.gguf"
            if dest.exists():
                raise FileExistsError(dest)
            tmp = Path(folder)/dest.name
            subprocess.run([args.bin/"llama-quantize", base, tmp, fmt, "4"], check=True)
            prompt = "<|im_start|>user\n中国的首都是哪里？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            subprocess.run([args.bin/"llama-simple", "-m", tmp, "-n", "16", prompt], check=True)
            tmp.rename(dest)


if __name__ == "__main__":
    main()
