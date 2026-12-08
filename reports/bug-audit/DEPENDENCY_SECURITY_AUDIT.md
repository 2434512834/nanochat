# 依赖和供应链

检查 pyproject.toml、uv.lock、Rust 扩展和数据/模型入口。本轮环境 PyTorch 2.9.1+cu128，CUDA 12.8，TorchAO 0.15.0，Liger 0.8.0，tiktoken 0.11.0，Tokenizer regex 绑定已固定。真实 CUDA 分派显示 RTX 5060 Ti 的 SM120 不满足本项目 FA3 SM90 接口约束，且当前镜像未装 FA2，实际使用 PyTorch SDPA。

模型加载统一经过 weights_only=True，当前版本的 numeric checkpoint 与部署包校验 SHA256、产物身份和路径约束，部署发布采用临时目录及原子不覆盖重命名。完整依赖 CVE/SBOM 及全库密钥扫描本轮未完成。系统 pip check 报镜像自带 pygobject 3.42.1 缺 pycairo，模型工作流未触发该依赖。

实测 Python 3.11.12、cuDNN 91002。离线自检使用 Python 进程内 DNS/TCP/UDP 调用限制和空缓存执行，宿主容器未授予创建独立网络 namespace 的能力。
