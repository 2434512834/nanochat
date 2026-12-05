# Tokenizer 训练代码文件流程图

方框标出源码文件或产物。箭头标注脚本调用、函数调用或产物交接。

```mermaid
flowchart TD
    A["launchers/speedrun.sh"] --> B{"已设置 NANOCHAT_TOKENIZER_DIR？"}
    B -->|是| U["scripts/tokenizer/reuse_tokenizer.py<br/>校验并复制已有产物"]
    U --> P
    B -->|否，调用 Python 模块| C["scripts/tokenizer/tok_train.py<br/>main()：解析参数、校验语料清单与审计报告"]
    C --> D["scripts/tokenizer/tok_train_validation.py<br/>参数校验与内存预检"]
    D --> E{"--dry-run？"}
    E -->|是| F["预检结束"]
    E -->|否| G["scripts/tokenizer/tok_train.py<br/>iter_manifest_training_texts()"]
    G --> H["nanochat/tokenizer/text.py<br/>tokenizer_document_window()：处理单条文本"]
    H -->|按数据集字符预算产出文本| I["nanochat/tokenizer/tokenizer.py<br/>RustBPETokenizer.train_from_iterator()"]
    I -->|调用 Rust 训练，按配置传入内存上限| J["nanochat/tokenizer/rustbpe/src/lib.rs<br/>train_from_iterator()：学习 BPE 合并规则"]
    J -->|返回合并规则| K["nanochat/tokenizer/tokenizer.py<br/>构建 tiktoken 编解码器"]
    K --> L["scripts/tokenizer/tok_train.py<br/>校验词表和字符数 → build_token_bytes()<br/>重新校验输入证据 → write_tokenizer_artifacts()"]
    L --> P["Tokenizer 产物<br/>合并规则、特殊 token、字节长度表、元数据"]
    P --> M["scripts/evaluation/tok_eval.py<br/>评测入口"]
    M --> N["tasks/tokenizer/tok_eval.py<br/>计算分词指标并按参数生成报告"]
    N -->|speedrun 接着启动 BASE| O["scripts/base/base_train.py"]
    O -->|load_tokenizer_bundle| Q["nanochat/tokenizer/tokenizer.py<br/>加载并校验 Tokenizer 产物"]
    R["后续训练或评测入口"] --> S["nanochat/runtime/checkpoint_manager.py<br/>加载 checkpoint 并检查分词器指纹与词表大小"]
    S -->|load_tokenizer_bundle| Q
```

也可以在 WSL 的仓库根目录通过 `python -m scripts.tokenizer.tok_train` 单独进入训练入口。单独运行该模块时，评测与 BASE 由各自入口启动。
