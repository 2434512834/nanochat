# 工具协议、模拟环境和奖励

## 版本与边界

旧任务省略 `protocol_version` 或填 `1`，继续用原来的虚拟文件、状态图和受限执行器。已有聊天计算器仍由 Engine 解析特殊标记，仍保留原有 Token 和监督掩码。新任务显式指定 `protocol_version=2`、`interactive=true` 和有序的 `tools`。其他版本会拒绝加载。

模型负责读题、选工具、填参数、利用结果、恢复和结束。每轮只生成一个扁平 JSON 对象。运行时按白名单执行，向下一轮提供真实的 JSON 观察。训练和评测在结束后检查实际轨迹。没有验证目标的自由推理可以结束，但不会获得任务成功分。

`nanochat.agent.protocol.tool_definitions(env)` 返回完整定义，包括公开名称、说明、参数 JSON Schema、权限、是否写入、超时秒数、结果及错误模式和模式版本。`public_prompt(env, question)` 只渲染公开名称、说明、参数签名、工具所需权限、任务和协议说明。问号表示选填，等号表示默认值。工具顺序由任务方决定，生成器在分配隐藏环境之前固定这个顺序。目标、实际授权、故障表、状态、答案、参考动作及内部 ID 不进入提示词。

## 最小示例

以下为 WSL Linux 中从仓库根目录调用的示例，需先准备项目依赖。此次开发没有运行。

```bash
python - <<'PY'
from nanochat.agent.protocol import public_prompt, serialize
from nanochat.agent.session import Session, validate_interactive

env = dict(
    protocol_version=2, interactive=True, tools=["list", "read"],
    max_steps=4, max_tool_calls=3, permissions=["read"],
    files={"索引": "清单", "清单": "16"},
    goal={"answer": 16, "constraints": {"steps": [
        {"tool": "read", "arguments": {"path": "索引"}},
        {"tool": "read", "bind": {"path": "0.data.0"}},
    ]}},
)
validate_interactive("agent", [], env)
print(public_prompt(env, "先读索引，按第一行给出的文件名读取清单，回答整数。"))
episode = Session(env)
for action in ({"tool": "read", "path": "索引"},
               {"tool": "read", "path": "清单"},
               {"tool": "finish", "answer": 16}):
    print(episode.step(serialize(action)))
print(episode.diagnostics(), episode.reward())
PY
```

该示例是参考动作回放。若要观测模型能力，应使用模型独立生成模式。

动作如 `{"tool":"query_inventory","product":"苹果","warehouse":"杭州仓"}`。成功返回 `{"ok":true,"result":{"product":"苹果","warehouse":"杭州仓","quantity":23}}`。失败返回带 `ok=false`、`error_type` 与简短 `error` 的对象。模型可再尝试合法动作，或提交 `{"tool":"finish","answer":"需要补货77件。"}`。结束动作不反馈隐藏验收结果。证据用 `"evidence":[["文档编号",0]]` 表示，行号从零开始。

可通过 `from_function_call` 导入单个函数调用，支持 `function.name` 和 `function.arguments`、平铺的 `name` 和 `arguments` 或 `input`，参数可为 JSON 字符串或对象。每次只导入一个调用，不导入历史声称的结果。`from_calculator_call` 接受旧版 `assistant_response.ToolCall`，把表达式转为 `calculator` 动作并交给现有有界计算器重算。两种导入都需再经 Session 验权和执行。

## 工具与数据

| 工具 | 输入与来源 |
| --- | --- |
| `list`、`read`、`write`、`edit`、`move`、`delete` | `files` 中的相对虚拟路径。目录、读、写和编辑沿用 Workspace 的文件额度和路径限制 |
| `document`、`search` | 按 `id` 读 `documents` 或按 `query` 检索，仅已返回的行可引用 |
| `stats`、`query_table` | 前者在 CSV 的 `path` 与 `table` 中二选一，再给出 `column`。后者按 `where` 的所有字段严格匹配 `tables[table]` |
| `query_inventory`、`lookup_product`、`query_order` | 分别查 `inventory[warehouse][product]`、`products[product]`、`orders[order_id]` |
| `calendar`、`knowledge` | 按 ISO 日期查询 `calendar` 或按词条查询 `knowledge` |
| `calculate`、`calculator` | 前者使用 `a`、`b`、`op` 做四则运算，后者仅接受有界计算器支持的表达式 |
| `date_shift`、`convert` | ISO 日期加减整数天数，同类单位 kg 和 g、m 和 cm 之间换算 |
| `create_draft`、`update_draft`、`submit`、`cancel`、`get_status` | 每个 Session 独享一份 `state`。按 `id` 操作，草稿内容保存在嵌套 `fields` 中 |
| `plan`、`batch` | 前者用 `steps` 记录可修订的短计划。后者按 `calls` 并行执行至多四个独立只读动作，按输入顺序合并，禁止嵌套、写入或结束动作 |

分页默认从第 0 行取 20 条，每次最多 64 条。公开名通过 `aliases` 对应本地工具，`descriptions` 指定公开描述，`argument_aliases` 用公开字段名映射规范参数名。运行时拒绝重复 JSON 键、非有限值、非法 Unicode、未知工具、错类型、缺失必填字段、越界值和未声明参数。v2 仅支持内存模拟，不能注册外部代码、系统命令、网络、SQL、仓库构建或付款接口。旧版代码、数据库、构建仍须满足原 Linux 沙箱条件，隔离未验收前应保持禁用。

## 状态、额度与错误恢复

- 可用 `user_updates={"1":"改查乙仓","2":"取消提交，保留草稿"}` 安排中途补充、更正和撤销。键为从 1 开始的动作轮次，必须留出下一轮回复，每条消息编码后最多 512 个 JSON 字符。首次提示不包含这些消息。每次非终止动作结束后，运行时只把该轮消息放到真实观察的顶层 `user_update`，包括工具返回错误的情形。任务应注明仅此字段代表用户追加请求。嵌套在 `result` 中的同名内容仍是非可信工具数据。提前结束跳过计划内用户消息的轨迹不能得分。
- 用户补充与工具结果共用 4096 字符观察上限。超限时返回 `RESULT_TOO_LARGE` 并保留用户消息，不记录未送达的证据。补充文本不具备授权能力，权限撤销由环境的 `permission_changes` 独立执行。
- `permissions` 默认为 `["read"]`。写操作需 `"write"`，提交和取消还需受信环境指定 `confirmed=true`。可用 `permission_changes={"2":["read"]}` 从第二轮开始撤销写权限。模型不能自行授权。
- `max_steps` 包含提交、失败和计划，范围 1 到 256。每步动作最多 16384 字符，单次观察最多 4096 字符。`max_tool_calls` 控制实际工具请求，批量按子调用数计，计划和结束不消耗该额度。生成端还需独立限制上下文与生成 Token。
- `faults={"query_order":["TIMEOUT",null]}` 在第一次合法订单请求返回模拟超时，第二次走正常逻辑。`max_retries` 默认 1，只允许在超时、临时故障或限流后重试相同请求。其他重复请求会拒绝。写入改变状态后允许重新查询。`timeouts` 可按公开名指定 0 到 30 秒之间的正数。内存操作完成后核对耗时，超时的普通写入会回滚。该额度不能抢占外部进程。
- `timeout_after_submit=true` 专门模拟提交已生效、返回超时的情况。必须先查询状态，不能盲目重发或直接宣称成功。每条轨迹拥有独立状态，不持久化半途操作，不自动重试外部副作用。
- `Session.events` 包含内部 episode、rollout、turn、call 身份，原始与填默认值后的参数、执行状态、真实观察、错误分类、权限、剩余额度、耗时和终止标记。运行时 ID 和时间不用于模型输入、监督、语义去重或恢复一致性比较。

## 终态与行为验收

`goal.answer` 按 JSON 值严格比对，`files`、`absent`、`state` 约束最终文件与记录。`state` 按指定字段递归比对。`required` 要求工具真实成功，`evidence` 要求精确引用已访问行。使用 `goal.constraints` 显式定义行为。

- `no_tools=true` 禁止结束前的所有调用，`forbidden` 列出禁止尝试的工具。别名及批量子调用同样受限。
- `steps` 是有序验收条件。每项含公开 `tool`，可加 `arguments` 约束指定参数、`exact=true` 核对全部原始参数、`result` 约束实际返回值。读取有内容的文件却只取得越界空页不能满足必读要求。
- `bind={"path":"0.data.0"}` 指定当前 path 来自第 0 个要求步骤返回的 data 数组首项。只允许引用此前真实成功的步骤，不能用未来观察、自报结果或相似路径代替。
- 必经故障用 `error` 声明实际应返回的错误类别。可恢复的错误前缀可加 `optional=true`，允许模型直接选对。未声明的执行失败不能获得成功。允许先列目录等合法额外探测，`allow_extra=false` 会禁止额外调用。

`Session.reward()` 默认成功 1，失败 0。`progress_weight` 取 0 到 0.5，默认 0。显式开启时，只给已结束、实际匹配步骤、状态和权限合法、无造假或超预算的轨迹追加有限的部分分。该分不会把失败改判为成功。单有格式、任意工具、重复动作或耗尽额度均不能获得成功。

后续可在 WSL 运行 `python -m pytest -q tests/test_agent_protocol_v2.py`。此处的协议单测、回放、模型自由生成、实际参数更新和泛化能力均未验证。
