# 扩展对话协议

在 WSL Linux 的项目目录中，为新训练创建独立的 tokenizer：

```bash
python -m scripts.tok_train --chat-tokens --vocab-size 8192 \
  --dataset-path /path/to/train-data --output-dir /path/to/chat-tokenizer
export NANOCHAT_TOKENIZER_DIR=/path/to/chat-tokenizer
```

`--vocab-size` 包含新增的八个标记。已有 tokenizer 也能通过
`tokenizer.with_chat_tokens()` 创建一个追加标记的副本，该方式保留每个原有
普通 token 和特殊 token 的 ID，词表增加八项。新模型的词表须绑定最终
tokenizer。新训练与精确续训使用同一 tokenizer 快照和对话协议 v4
checkpoint 绑定。旧协议 checkpoint 不在本次迁移范围内。
MiniMind 6400 基准继续使用原有命令和 tokenizer。

| 内容 | 原有注册表 | 扩展注册表 |
| --- | --- | --- |
| System | 成对重复的 User 标记 | 独立的 `system_start/end`，SFT 屏蔽整段 |
| 工具 | `python` 与 `python_output` | 继续支持原格式，另支持成对的 `tool_call` 与 `tool_result` |
| Thinking | 原有结构化推理段 | 显式提供 `thinking` part 才产生边界，边界与正文均以 reasoning 区域监督 |
| 多模态 | 已有预留 | 沿用已有预留 |

通用工具使用同一个 assistant 消息内按顺序配对的 parts。每个调用后紧跟
对应结果，一轮可包含多组配对。外部结果的边界和正文全部屏蔽，调用的
边界和正文参与监督。调用使用现有 agent action envelope，工具名在
`action.tool`，其余字段是工具参数。

```json
{"messages":[
  {"role":"system","content":"简短回答。"},
  {"role":"user","content":"杭州天气如何？"},
  {"role":"assistant","content":[
    {"type":"thinking","text":"需要查询杭州的天气。"},
    {"type":"tool_call","text":"{\"action\":{\"tool\":\"weather\",\"city\":\"杭州\"}}"},
    {"type":"tool_result","text":"晴，25°C"},
    {"type":"text","text":"杭州晴，25°C。"}
  ]}
]}
```

推理时，使用 tokenizer 的 `render_for_completion` 渲染包含末尾 assistant
占位的消息。向 `Engine.generate_batch` 传入 `pause_on_tool_call=True` 和
`return_metadata=True`。若 `finish_reason == "tool_call"`，返回序列包含调用
结束标记。使用 `nanochat.chat_protocol.read_tool_call(tokenizer, tokens)`
读取调用，由上层校验工具名与参数并执行。然后调用
`append_tool_result(tokenizer, tokens, result_text)` 注入结果，把返回的 token
前缀继续交给引擎；原生成前缀无需重新分词。调用方负责总 token 预算、工具
权限与执行失败处理。

HF 导出和校验：

```bash
python -m scripts.convert_model export --source sft --model-tag YOUR_TAG \
  --format hf --output /path/to/hf-export
python -m scripts.convert_model verify --model /path/to/hf-export
```

本地加载使用现有 Nanochat Transformers 适配器。其 `apply_chat_template`
接受同样的 messages，工具结果注入由上层控制。
