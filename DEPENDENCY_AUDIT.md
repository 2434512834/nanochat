# 依赖核查

审计覆盖 `pyproject.toml`、`uv.lock`、`data/requirements.txt` 和 `data/data_auditor/requirements.txt`。核对静态与函数内导入、动态模块名、CLI、子进程、Shell、配置、Notebook 和锁文件的反向引用。

## 已删除

仅移除开发组的 `python-dotenv>=1.2.1`。未发现 dotenv 导入、load_dotenv 调用、dotenv 命令或配置加载入口，锁文件也没有其他包依赖它。读取环境变量、外部注入和 Git 忽略的 .env 文件均未改动。个人脚本若靠此开发组提供 dotenv，需要自行声明依赖。

在 WSL 独立副本中用 `uv lock --offline` 更新，再以 `uv lock --check --offline` 校验。解析记录从 114 变为 113。锁文件只删除两条开发依赖引用和 python-dotenv 1.2.1 包记录，无其他版本漂移。清理后测试使用未提供 dotenv 的环境，未卸载用户已有环境中的任何包。

## 保留与风险

| 依赖或组合 | 核实的用途和决定 |
|---|---|
| torch、CPU/GPU extras、setuptools | 根依赖固定 torch 2.9.1，额外组参与索引选择，CPU 与 cu128 互斥。锁内存在 torch 到 setuptools 的条件边。保留安装契约。 |
| filelock、jsonschema、kernels | 文件锁、奖励结构校验、FA3 动态加载及离线预检。安装 kernels 不保证 GPU 内核缓存可用。 |
| numpy、pyarrow | 预取、SFT 随机数状态、分片和 Parquet 读写。 |
| rustbpe、tiktoken | 训练和编码实现分工不同。保留 tiktoken 0.11.0 及快照版本约束。 |
| wandb | BASE、SFT 和 RL 入口导入。关闭联网记录时也需要可导入。 |
| psutil | 仓库直接引用主要在受限执行环境的禁用列表。ipykernel 依赖它。尚未在无 psutil 的基础环境验证运行和内存监控，保留直接版本下限作为待确认项。 |
| pytest、ipykernel、matplotlib | 测试、两个开发 Notebook、实验图表。无常规训练导入不足以认定废弃。 |
| pillow、ijson、openpyxl、xlrd、PyYAML | 图像输入、流式 JSON、工作簿、旧 XLS 和 YAML。独立数据审计入口支持 uv 的 --no-project 模式，两份 requirements 有独立安装边界。 |
| 可选内核与外部模型环境 | FA2、FLA、bitsandbytes、PEFT、Transformers 等按功能加载。原生栈与本地 Qwen 栈的 torch 版本不同，未合并环境。 |

PyYAML 和 Jinja2 在主项目有实际导入，当前由其他包传递安装。可后续单独评估直接声明。旧 XLS 测试另用了 xlwt 创建夹具，验证时在临时目录补齐，未转为生产依赖。

本次校验了锁文件和已有 Linux 环境的实际执行。未在所有 Python 版本、平台和每种 extra 下从空环境重新安装。
