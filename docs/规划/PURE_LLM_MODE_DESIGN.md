# 纯 LLM 模式

在 WSL 项目根目录使用已有模型环境与检查点。

```bash
python -m scripts.chat_cli --pure-llm-mode --prompt '计算 27+35'
python -m scripts.chat_cli --tools calculator --prompt '计算 27+35'
```

也可以保存以下 JSON 并用 --generation-config 指定。

```json
{"generation_config_version":1,"pure_llm_mode":true}
```

- chat_cli、chat_eval、fixed_eval、reasoning_eval 使用共享配置。只接受布尔值。纯模式优先于 enable_tools、--tools calculator 和 CLI 旧开关。未启用时沿用原工具默认值，序列化省略 false 以保留既有配置指纹。
- GenerationConfig 将工具权限归零。CLI 和 reasoning_eval 还透传纯模式，chat_eval 与 fixed_eval 传递生效后的 enable_tools=False。直接调用 Engine.generate_steps 或 generate_batch 可传 pure_llm_mode=True。没有设置全局环境变量。
- Engine 在采样前关闭工具。活动行只能取采样 token。禁用工具的响应解析器拒绝外部来源掩码或事件。正常 EOS、BOS、预算、分词、Embedding、Attention、FFN、LM Head、KV Cache、温度、top-k 和随机种子保持原逻辑。
- 生成期间允许模型自己输出数字、程序和工具标记，不执行这些程序。格式解析可以报错、提取模型写出的段落，不按题补写。新增工具或规则必须在采样之外保持关闭，新增入口必须传递有效权限并测试来源。
- 纯模式约束本次请求。请用新会话比较模式，调用者提供的任意 token 前缀无法自动识别旧工具结果。工具增强仅开放已有计算器。评测中 Python 判题仅用于生成后评分。此配置不控制训练作业、任意宿主 Python 插件或其他独立脚本。
