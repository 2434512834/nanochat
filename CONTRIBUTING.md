# 参与 Nanochat 开发

在 Linux 或 WSL 的仓库根目录执行下列命令。`uv.lock` 随依赖变更一起提交。

```bash
uv sync --locked --extra cpu --extra hf --extra eval --group dev
source .venv/bin/activate
ruff check nanochat scripts data eval advanced_llm tests experiments tasks rsi
ruff format --check nanochat/__main__.py nanochat/data_profile.py scripts/run_training.py
python -m nanochat --help
for launcher in runs/*.sh; do bash -n "$launcher" || exit 1; done
python -m pytest -q tests/test_training_entrypoints.py tests/test_checkpoint_execution.py
python -m nanochat smoke --device-type cpu --mode smoke
```

在 CPU 或 GPU 环境中启用 `--extra hf --extra eval` 后，运行 `python -m pytest -q tests/test_minimind_eval.py`。测试使用本地随机初始化的微型 Qwen3 和合成输入，无需联网或下载模型。具备 Qwen3.5 类的 Transformers 5 环境还会检查混合注意力模型。完整测试使用 `python -m pytest -q`。要复现 [CPU CI](.github/workflows/ci.yml) 的离线设置，先执行以下命令。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
```

在另一个终端验证 CUDA，避免继承 CPU 的设备屏蔽设置。

```bash
uv sync --locked --extra gpu --group dev
source .venv/bin/activate
python -m nanochat train gpu auto check
python -m pytest -q tests/test_gpu_integration_regressions.py tests/test_kv_cache_gpt.py
python -m nanochat smoke --device-type cuda --mode smoke
```

## FA2 梯度验收

PyTorch SDPA 的 Math 与 Flash 后端在 BF16 中会有不同的舍入结果。按 [HF 注意力接口](https://huggingface.co/docs/transformers/en/attention_interface)固定 PyTorch Flash 内核，对比外部 FA2 的梯度、Adam 矩和首步参数变化。另用独立 FP32/FP64 计算检查 Math 后端。

[FA2 2.8.3 的构建脚本](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/setup.py)启用了 [NVCC 快速数学](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#use-fast-math-use-fast-math)。在 RTX 4060 Ti 上，官方 wheel 与 PyTorch 2.9.1 的梯度相对 L2 误差可能超过 `1e-3`。严格对照使用下面的独立环境，移除该编译选项。常规训练仍可使用标准 wheel。

在 Linux x86_64 或 WSL 的仓库根目录执行，需要 CUDA 12.8 Toolkit 和 C++ 编译器。示例针对计算能力 8.x，完整源码编译耗时较长。

```bash
(
  set -eu
  work=$(mktemp -d)
  export UV_PROJECT_ENVIRONMENT="$work/venv"
  uv sync --locked --python 3.12 --extra gpu --group dev
  source "$UV_PROJECT_ENVIRONMENT/bin/activate"
  uv pip install 'setuptools>=75,<81' wheel ninja einops==0.8.2
  python - "$work" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys, tarfile, tomllib
from urllib.request import urlretrieve

work = Path(sys.argv[1])
packages = tomllib.loads(Path("uv.lock").read_text())["package"]
source = next(p["sdist"] for p in packages if p["name"] == "flash-attn" and p["version"] == "2.8.3")
archive = work / "fa2.tar.gz"
urlretrieve(source["url"], archive)
if "sha256:" + sha256(archive.read_bytes()).hexdigest() != source["hash"]:
    raise SystemExit("FA2 source hash mismatch")
with tarfile.open(archive) as tar:
    tar.extractall(work, filter="data")
setup = work / "flash_attn-2.8.3" / "setup.py"
text = setup.read_text()
flag = '    "--use_fast_math",\n'
if text.count(flag) != 1:
    raise SystemExit("Unexpected FA2 compiler flags")
setup.write_text(text.replace(flag, ""))
PY
  export FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=2 NVCC_THREADS=1
  uv pip install --no-build-isolation --no-deps "$work/flash_attn-2.8.3"
  python -c 'import torch, flash_attn; assert torch.cuda.is_bf16_supported()'
  python -m pytest -q -rs tests/test_gqa_training_scale.py tests/test_cuda_sdpa_reference.py \
    tests/test_autoregressive_numerics.py::test_bf16_fa2_gqa_gradient_against_sdpa \
    tests/test_autoregressive_numerics.py::test_decoder_first_update_and_adam_moments_match
)
```

## 修改约定

- 训练入口通过 `main()` 启动。导入模块时避免解析参数、初始化进程组或写入模型。新增一级命令需更新 [命令注册表](nanochat/__main__.py)。
- 共享训练逻辑放在 `nanochat/training/`。变更恢复逻辑时，同时验证新训练、中断重启、旧格式读取及不兼容数据被拒绝的情况。
- 用 `git diff -w` 可聚焦训练入口的逻辑变化。执行验收时保持源码稳定，训练记录会检查归档期间文件是否被修改。

修复训练、推理或数据问题时，请提供最小复现、预期行为、依赖版本与测试命令。GPU 相关变更同时记录显卡、驱动、后端、精度和上下文长度。涉及数值误差时，使用同一输入、随机种子和计算精度，并保留有独立验证价值的断言。

训练配方放在 `configs/`，语料样例放在 `data/`，评估输入放在 `eval/fixtures/`，实验输出放在 `outputs/`。提交前确认数据、模型和第三方代码的来源与许可。性能结论须附硬件、参数、测量方法和可复现命令。
